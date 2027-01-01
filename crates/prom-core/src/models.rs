//! Fast local GGUF / HuggingFace / Ollama model inventory & non-destructive tier symlink organizer.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub tier_hint: String,
    pub role: String,
    pub size_gib: f64,
    pub shards: usize,
    pub path: String,
    pub resolved_path: String,
    pub shard_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaleFileEntry {
    pub size_gib: f64,
    pub path: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInventory {
    pub models: Vec<LocalModelEntry>,
    pub stale_files: Vec<StaleFileEntry>,
    pub total_unique_gib: f64,
    pub total_stale_gib: f64,
}

fn is_valid_gguf(p: &Path) -> bool {
    let Ok(mut f) = File::open(p) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn split_base_name(name: &str) -> Option<(String, usize)> {
    let stem = name.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let before_of = &stem[..of_pos];
    let idx_pos = before_of.rfind('-')?;
    let shard_num: usize = before_of[idx_pos + 1..].parse().ok()?;
    Some((before_of[..idx_pos].to_string(), shard_num))
}

fn classify_model(name: &str, size_gib: f64) -> (&'static str, &'static str) {
    let low = name.to_ascii_lowercase();
    if low.contains("mmproj") {
        return ("vision-mmproj", "multimodal");
    }
    if low.contains("z_image") || low.contains("hunyuan") {
        return ("diffusion", "image-3d");
    }
    if low.contains("dory") {
        return (
            "xs",
            if low.contains("ablit") {
                "dory-uncensored"
            } else {
                "dory"
            },
        );
    }
    if size_gib <= 6.0 {
        return (
            "xs",
            if low.contains("ablit") || low.contains("uncens") {
                "uncensored"
            } else {
                "coding"
            },
        );
    }
    if size_gib <= 22.0 {
        return (
            "caveman",
            if low.contains("ablit") || low.contains("uncens") || low.contains("heretic") {
                "uncensored"
            } else {
                "coding"
            },
        );
    }
    (
        "xl",
        if low.contains("ablit")
            || low.contains("uncens")
            || low.contains("heretic")
            || low.contains("unbound")
        {
            "uncensored"
        } else {
            "coding"
        },
    )
}

fn walk_dir_collect(
    root: &Path,
    catalog_skip: &Path,
    ggufs: &mut Vec<PathBuf>,
    stale: &mut Vec<(PathBuf, &'static str)>,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p == catalog_skip {
            continue;
        }
        if p.file_name().and_then(|s| s.to_str()) == Some("blobs") {
            if let Ok(b_ent) = std::fs::read_dir(&p) {
                for b in b_ent.flatten() {
                    let bp = b.path();
                    if let Some(nm) = bp.file_name().and_then(|s| s.to_str())
                        && (nm.ends_with("-partial") || nm.ends_with(".part"))
                    {
                        stale.push((bp, "partial-blob"));
                    }
                }
            }
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_dir() {
            walk_dir_collect(&p, catalog_skip, ggufs, stale, depth + 1);
        } else {
            let nm = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if nm.ends_with(".part") || nm.ends_with("-partial") {
                stale.push((p, "partial-download"));
            } else if nm.ends_with(".gguf") {
                ggufs.push(p);
            }
        }
    }
}

/// Scan `roots` for valid GGUF models (preserving complete multi-shard groups, deduped by primary
/// target) plus stale partial files.
pub fn scan_local_models(roots: &[PathBuf]) -> ModelInventory {
    let mut raw_ggufs = Vec::new();
    let mut raw_stale = Vec::new();
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let catalog_skip = home.join("models/catalog");

    for root in roots {
        if root.exists() {
            walk_dir_collect(root, &catalog_skip, &mut raw_ggufs, &mut raw_stale, 0);
        }
    }

    let mut shard_groups: BTreeMap<String, Vec<(usize, PathBuf)>> = BTreeMap::new();
    let mut singles: Vec<PathBuf> = Vec::new();

    for p in raw_ggufs {
        let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if let Some((stem, shard_idx)) = split_base_name(nm) {
            let dir_key = format!(
                "{}::{}",
                p.parent().map(|d| d.display().to_string()).unwrap_or_default(),
                stem
            );
            shard_groups.entry(dir_key).or_default().push((shard_idx, p));
        } else {
            singles.push(p);
        }
    }

    let mut seen_primaries: HashSet<PathBuf> = HashSet::new();
    let mut unique_blobs: HashSet<PathBuf> = HashSet::new();
    let mut total_unique_bytes = 0u64;
    let mut models = Vec::new();

    for p in singles {
        let Ok(canon) = std::fs::canonicalize(&p) else {
            continue;
        };
        if !seen_primaries.insert(canon.clone()) || !is_valid_gguf(&p) {
            continue;
        }
        let bytes = std::fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
        if bytes < 128 * 1024 * 1024 {
            continue;
        }
        if unique_blobs.insert(canon.clone()) {
            total_unique_bytes += bytes;
        }
        let size_gib = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        let (tier_hint, role) = classify_model(&name, size_gib);
        models.push(LocalModelEntry {
            name,
            tier_hint: tier_hint.into(),
            role: role.into(),
            size_gib: (size_gib * 100.0).round() / 100.0,
            shards: 1,
            path: p.display().to_string(),
            resolved_path: canon.display().to_string(),
            shard_paths: vec![p.display().to_string()],
        });
    }

    for (_k, mut grp) in shard_groups {
        grp.sort_by_key(|(idx, _)| *idx);
        let primary = &grp[0].1;
        let Ok(p_canon) = std::fs::canonicalize(primary) else {
            continue;
        };
        if !seen_primaries.insert(p_canon.clone()) || !is_valid_gguf(primary) {
            continue;
        }
        let mut group_bytes = 0u64;
        let mut shard_paths = Vec::with_capacity(grp.len());
        for (_, sp) in &grp {
            if let Ok(c) = std::fs::canonicalize(sp)
                && let Ok(m) = std::fs::metadata(&c)
            {
                group_bytes += m.len();
                if unique_blobs.insert(c) {
                    total_unique_bytes += m.len();
                }
            }
            shard_paths.push(sp.display().to_string());
        }
        let size_gib = (group_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let name = primary
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        let (tier_hint, role) = classify_model(&name, size_gib);
        models.push(LocalModelEntry {
            name,
            tier_hint: tier_hint.into(),
            role: role.into(),
            size_gib: (size_gib * 100.0).round() / 100.0,
            shards: shard_paths.len(),
            path: primary.display().to_string(),
            resolved_path: p_canon.display().to_string(),
            shard_paths,
        });
    }

    models.sort_by(|a, b| b.size_gib.total_cmp(&a.size_gib));

    let stale_files: Vec<StaleFileEntry> = raw_stale
        .into_iter()
        .map(|(p, kind)| {
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let gib = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            StaleFileEntry {
                size_gib: (gib * 100.0).round() / 100.0,
                path: p.display().to_string(),
                kind: kind.into(),
            }
        })
        .collect();

    let total_unique_gib = (total_unique_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
    let total_stale_gib = (stale_files.iter().map(|s| s.size_gib).sum::<f64>() * 100.0).round() / 100.0;

    ModelInventory {
        models,
        stale_files,
        total_unique_gib,
        total_stale_gib,
    }
}

/// Organize complete shard symlinks inside `catalog_dir/{xs,caveman,xl,diffusion,vision-mmproj}/`
/// without moving or duplicating HF/Ollama blobs (so `model_setup` never redownloads).
pub fn organize_model_symlinks(
    inv: &ModelInventory,
    catalog_dir: &Path,
) -> anyhow::Result<Vec<String>> {
    let mut created = Vec::new();
    for m in &inv.models {
        let tier_dir = catalog_dir.join(&m.tier_hint);
        std::fs::create_dir_all(&tier_dir)?;
        for sp in &m.shard_paths {
            let src = Path::new(sp);
            if !src.is_file() {
                continue;
            }
            let fname = src
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|n| !n.is_empty() && *n != "." && *n != "..")
                .unwrap_or(&m.name);
            let link_path = tier_dir.join(fname);
            if std::fs::symlink_metadata(&link_path).is_ok() {
                let _ = std::fs::remove_file(&link_path);
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(src, &link_path)?;
            created.push(link_path.display().to_string());
        }
    }
    Ok(created)
}

/// Return standard model search roots for the current user (`~/models`, HF hub, `~/Downloads`, Ollama).
pub fn default_model_roots() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    vec![
        home.join("models"),
        home.join(".cache/huggingface/hub"),
        home.join("Downloads"),
        home.join(".ollama/models"),
    ]
}
