//! Native binary GGUF v2/v3 parser, MoE CPU-offload sizer (`--n-cpu-moe`),
//! and live `llama-server` `/props` inspection.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MoEOffloadPrefer {
    Gpu,
    #[default]
    Balanced,
    Cpu,
}

impl MoEOffloadPrefer {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gpu" | "fast" => Self::Gpu,
            "cpu" | "safe" => Self::Cpu,
            _ => Self::Balanced,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Balanced => "balanced",
            Self::Cpu => "cpu",
        }
    }

    fn reserve_gib(self) -> f64 {
        match self {
            Self::Gpu => 0.25,
            Self::Balanced => 1.5,
            Self::Cpu => 4.5,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GgufLayout {
    pub total_bytes: u64,
    pub n_layers: usize,
    pub gpu_weight_bytes: u64,
    pub moe_expert_bytes: u64,
    pub shards: usize,
}

fn read_u32_le(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str(r: &mut impl Read) -> std::io::Result<String> {
    let len = read_u64_le(r)? as usize;
    if len > 1_048_576 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf string too long",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn gguf_fixed_size(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, vtype: u32) -> std::io::Result<()> {
    skip_gguf_val_depth(r, vtype, 0)
}

fn skip_gguf_val_depth<R: Read + Seek>(r: &mut R, vtype: u32, depth: usize) -> std::io::Result<()> {
    if depth > 16 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf nested array recursion depth exceeded",
        ));
    }
    if let Some(sz) = gguf_fixed_size(vtype) {
        r.seek(SeekFrom::Current(sz))?;
        return Ok(());
    }
    if vtype == 8 {
        let len = read_u64_le(r)?;
        if len > 64_000_000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "gguf string skip length exceeds 64MB bound",
            ));
        }
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(());
    }
    if vtype == 9 {
        let elem_type = read_u32_le(r)?;
        let count = read_u64_le(r)?.min(2_000_000);
        if let Some(sz) = gguf_fixed_size(elem_type) {
            let skip = (count as i64).checked_mul(sz).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf array size overflow")
            })?;
            r.seek(SeekFrom::Current(skip))?;
        } else {
            for _ in 0..count {
                skip_gguf_val_depth(r, elem_type, depth + 1)?;
            }
        }
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "unknown gguf value type",
    ))
}

/// Resolve split GGUF shards (`foo-00001-of-00004.gguf` etc.) or single file.
pub fn resolve_gguf_shards(path: &Path) -> Vec<PathBuf> {
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if let Some(pos) = fname.rfind("-of-")
        && pos >= 5
        && fname.as_bytes()[pos - 5..pos].iter().all(|b| b.is_ascii_digit())
        && let Some(dir) = path.parent()
    {
        let total_part = fname[pos + 4..].trim_end_matches(".gguf");
        let prefix = &fname[..pos - 5];
        if total_part.bytes().all(|b| b.is_ascii_digit())
            && let Ok(total) = total_part.parse::<usize>()
            && total > 1
            && total <= 128
        {
            let mut out = Vec::with_capacity(total);
            for i in 1..=total {
                let p = dir.join(format!("{prefix}{i:05}-of-{total:05}.gguf"));
                if p.is_file() {
                    out.push(p);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }
    if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        Vec::new()
    }
}

/// Parse GGUF v2/v3 block_count and tensor sizes across all shards.
pub fn read_gguf_layout(model_path: &Path) -> GgufLayout {
    let shards = resolve_gguf_shards(model_path);
    if shards.is_empty() {
        return GgufLayout::default();
    }
    let mut layout = GgufLayout {
        n_layers: 40,
        shards: shards.len(),
        ..Default::default()
    };

    for (idx, shard) in shards.iter().enumerate() {
        let Ok(meta) = std::fs::metadata(shard) else {
            continue;
        };
        let fsize = meta.len();
        layout.total_bytes = layout.total_bytes.saturating_add(fsize);

        let Ok(file) = File::open(shard) else {
            continue;
        };
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 4];
        if r.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
            continue;
        }
        let Ok(ver) = read_u32_le(&mut r) else { continue };
        if !(2..=3).contains(&ver) {
            continue;
        }
        let Ok(tensor_count) = read_u64_le(&mut r) else { continue };
        let Ok(kv_count) = read_u64_le(&mut r) else { continue };
        if tensor_count > 500_000 || kv_count > 50_000 {
            continue;
        }
        let mut align: u64 = 32;
        for _ in 0..kv_count {
            let Ok(key) = read_gguf_str(&mut r) else { break };
            let Ok(vtype) = read_u32_le(&mut r) else { break };
            if idx == 0 && key.ends_with(".block_count") && matches!(vtype, 2..=5 | 10..=11) {
                let val = match vtype {
                    4 => read_u32_le(&mut r).ok().map(|v| v as u64),
                    10 => read_u64_le(&mut r).ok(),
                    _ => {
                        let _ = skip_gguf_val(&mut r, vtype);
                        None
                    }
                };
                if let Some(v) = val
                    && (1..=256).contains(&v)
                {
                    layout.n_layers = v as usize;
                }
                continue;
            }
            if key == "general.alignment" && vtype == 4 {
                if let Ok(a) = read_u32_le(&mut r) {
                    align = (a as u64).max(1);
                }
                continue;
            }
            if skip_gguf_val(&mut r, vtype).is_err() {
                break;
            }
        }

        let mut items: Vec<(u64, String)> = Vec::with_capacity((tensor_count as usize).min(4096));
        let mut ok_tensors = true;
        for _ in 0..tensor_count {
            let Ok(tname) = read_gguf_str(&mut r) else { ok_tensors = false; break };
            let Ok(nd) = read_u32_le(&mut r) else { ok_tensors = false; break };
            if nd > 16 || r.seek(SeekFrom::Current((nd as i64) * 8 + 4)).is_err() {
                ok_tensors = false;
                break;
            }
            let Ok(off) = read_u64_le(&mut r) else { ok_tensors = false; break };
            items.push((off, tname));
        }
        if !ok_tensors {
            continue;
        }
        let Ok(pos) = r.stream_position() else { continue };
        let data_start = pos.div_ceil(align) * align;
        let data_len = fsize.saturating_sub(data_start);
        items.sort_by_key(|a| a.0);
        for i in 0..items.len() {
            let (off, ref tname) = items[i];
            let nxt = items.get(i + 1).map(|x| x.0).unwrap_or(data_len);
            let sz = nxt.saturating_sub(off);
            if tname == "per_layer_token_embd.weight" || tname.contains(".nextn.") {
                continue;
            }
            layout.gpu_weight_bytes = layout.gpu_weight_bytes.saturating_add(sz);
            if tname.starts_with("blk.") && (tname.contains("_exps.") || tname.contains("_chexps.")) {
                layout.moe_expert_bytes = layout.moe_expert_bytes.saturating_add(sz);
            }
        }
    }
    if layout.gpu_weight_bytes == 0 {
        layout.gpu_weight_bytes = layout.total_bytes;
    }
    if layout.moe_expert_bytes == 0 {
        layout.moe_expert_bytes = (layout.gpu_weight_bytes as f64 * 0.88) as u64;
    }
    layout
}

/// Compute safe `--n-cpu-moe` layer offload count from dedicated VRAM + GGUF tensor layout.
pub fn compute_n_cpu_moe(
    model_path: &Path,
    vram_mb: u64,
    kv_cache_bytes: u64,
    prefer: MoEOffloadPrefer,
) -> (Option<usize>, String) {
    let layout = read_gguf_layout(model_path);
    if vram_mb == 0 || layout.total_bytes == 0 || layout.n_layers == 0 {
        return (None, "GGUF/VRAM sizing unavailable".into());
    }
    let gib = (1024u64 * 1024 * 1024) as f64;
    let total_vram_bytes = (vram_mb as f64) * 1024.0 * 1024.0;
    let reserve_bytes = prefer.reserve_gib() * gib;
    let budget = (total_vram_bytes - (kv_cache_bytes as f64) - reserve_bytes).max(0.0);

    let gpu_weights = layout.gpu_weight_bytes as f64;
    let moe_weights = layout.moe_expert_bytes as f64;
    if gpu_weights <= budget {
        let n_cpu = if prefer == MoEOffloadPrefer::Cpu {
            (layout.n_layers / 4).max(4)
        } else {
            0
        };
        return (
            Some(n_cpu),
            format!(
                "{}: n_cpu_moe={n_cpu}/{} ({:.1}G VRAM, {:.1}G GPU weights)",
                prefer.as_str(),
                layout.n_layers,
                total_vram_bytes / gib,
                gpu_weights / gib
            ),
        );
    }
    let non_moe = (gpu_weights - moe_weights).max(0.0);
    let gpu_for_moe = (budget - non_moe).max(0.0);
    let fit_layers = ((gpu_for_moe / moe_weights.max(1.0)) * (layout.n_layers as f64)).floor() as usize;
    let n_cpu = layout.n_layers.saturating_sub(fit_layers).min(layout.n_layers);
    (
        Some(n_cpu),
        format!(
            "{}: n_cpu_moe={n_cpu}/{} ({:.1}G VRAM, {:.1}G GPU weights)",
            prefer.as_str(),
            layout.n_layers,
            total_vram_bytes / gib,
            gpu_weights / gib
        ),
    )
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlamaServerProps {
    pub model_alias: String,
    pub total_slots: usize,
    pub n_ctx: usize,
}

pub fn parse_llama_server_props(val: &Value) -> LlamaServerProps {
    let model_alias = val
        .get("model_alias")
        .or_else(|| val.get("model_path"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let total_slots = val
        .get("total_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let n_ctx = val
        .pointer("/default_generation_settings/n_ctx")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    LlamaServerProps {
        model_alias,
        total_slots,
        n_ctx,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalBackendInfo {
    pub kind: String,
    pub url: String,
    pub online: bool,
    pub detail: String,
}

/// Managed local `llama-server` child process handle (drops cleanly without killing external `:8080`).
pub struct ManagedLlamaServer {
    pub pid: u32,
    pub model_id: String,
    pub port: u16,
    child: std::process::Child,
}

impl ManagedLlamaServer {
    pub fn spawn(
        bin: &Path,
        args: &[String],
        envs: &[(String, String)],
        model_id: &str,
        port: u16,
    ) -> anyhow::Result<Self> {
        let mut cmd = std::process::Command::new(bin);
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let child = cmd.spawn()?;
        let pid = child.id();
        Ok(Self {
            pid,
            model_id: model_id.to_string(),
            port,
            child,
        })
    }

    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        self.stop();
    }
}
