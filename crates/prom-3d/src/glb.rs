//! Zero-copy GLB 2.0 parser, writer, world QA auditor, terrain sampler & multi-actor composer.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use glam::{Quat, Vec3};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};

pub const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
pub const GLB_JSON_CHUNK: u32 = 0x4E4F_534A; // "JSON"
pub const GLB_BIN_CHUNK: u32 = 0x004E_4942; // "BIN\0"
const MAX_GLB_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GLB_JSON_BYTES: usize = 64 * 1024 * 1024;
const MAX_GLB_ACCESSOR_ELEMENTS: usize = 4_000_000;

#[derive(Debug, Clone)]
pub struct GlbDoc {
    pub doc: Value,
    pub bin: Vec<u8>,
}

pub fn parse_glb(path: &Path) -> Result<GlbDoc> {
    let meta = std::fs::metadata(path).with_context(|| format!("stat GLB {}", path.display()))?;
    if !meta.is_file() || meta.len() > MAX_GLB_FILE_BYTES {
        bail!("GLB {} is not a regular file within 256 MiB bound", path.display());
    }
    let raw = std::fs::read(path).with_context(|| format!("reading GLB {}", path.display()))?;
    parse_glb_bytes(&raw)
}

pub fn parse_glb_bytes(raw: &[u8]) -> Result<GlbDoc> {
    if raw.len() < 20 {
        bail!("file too short for GLB header");
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    if magic != GLB_MAGIC || version != 2 {
        bail!("invalid GLB header magic=0x{magic:08x} version={version}");
    }
    let j_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let j_type = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let Some(bin_off) = 20usize.checked_add(j_len) else {
        bail!("GLB JSON chunk length overflow");
    };
    if j_type != GLB_JSON_CHUNK || j_len > MAX_GLB_JSON_BYTES || bin_off > raw.len() {
        bail!("missing/corrupt JSON chunk");
    }
    let doc: Value = serde_json::from_slice(&raw[20..bin_off]).context("parsing glTF JSON")?;
    let mut bin = Vec::new();
    if let Some(hdr_end) = bin_off.checked_add(8)
        && hdr_end <= raw.len()
    {
        let b_len = u32::from_le_bytes(raw[bin_off..bin_off + 4].try_into().unwrap()) as usize;
        let b_type = u32::from_le_bytes(raw[bin_off + 4..bin_off + 8].try_into().unwrap());
        if b_type == GLB_BIN_CHUNK
            && let Some(bin_end) = hdr_end.checked_add(b_len)
            && bin_end <= raw.len()
        {
            bin = raw[hdr_end..bin_end].to_vec();
        }
    }
    Ok(GlbDoc { doc, bin })
}

pub fn write_glb(path: &Path, doc: &Value, bin: &[u8]) -> Result<()> {
    let mut jb = serde_json::to_vec(doc)?;
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let b_pad = (4 - (bin.len() % 4)) % 4;
    let total = 12 + 8 + jb.len() + 8 + bin.len() + b_pad;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_JSON_CHUNK.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&((bin.len() + b_pad) as u32).to_le_bytes());
    out.extend_from_slice(&GLB_BIN_CHUNK.to_le_bytes());
    out.extend_from_slice(bin);
    out.extend(std::iter::repeat_n(0u8, b_pad));
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = path.with_extension(format!("glb.tmp.{}", std::process::id()));
    std::fs::write(&tmp, &out)?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

fn type_components(t: &str) -> usize {
    match t {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 1,
    }
}

fn comp_byte_size(ct: u64) -> usize {
    match ct {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 4,
    }
}

enum AccessorSlice {
    ZeroFill(usize),
    View {
        count: usize,
        off: usize,
        stride: usize,
        elem_sz: usize,
        ct: u64,
        nc: usize,
    },
}

fn prepare_accessor_slice(glb: &GlbDoc, acc_idx: usize, default_ct: u64, nc_override: Option<usize>) -> Option<AccessorSlice> {
    let acc = glb.doc.get("accessors")?.as_array()?.get(acc_idx)?;
    let raw_count = usize::try_from(acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0)).ok()?;
    let ct = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(default_ct);
    let nc = nc_override.unwrap_or_else(|| {
        type_components(acc.get("type").and_then(|v| v.as_str()).unwrap_or("SCALAR"))
    });
    let Some(bvi) = acc.get("bufferView").and_then(|v| v.as_u64()) else {
        let len = raw_count.checked_mul(nc)?.min(MAX_GLB_ACCESSOR_ELEMENTS);
        return Some(AccessorSlice::ZeroFill(len));
    };
    let bv = glb.doc.get("bufferViews")?.as_array()?.get(usize::try_from(bvi).ok()?)?;
    let bv_off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0)).ok()?;
    let acc_off = usize::try_from(acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0)).ok()?;
    let off = bv_off.checked_add(acc_off)?;
    let elem_sz = comp_byte_size(ct).max(1);
    let min_stride = elem_sz.checked_mul(nc)?;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .and_then(|s| usize::try_from(s).ok())
        .unwrap_or(min_stride)
        .max(1);
    let max_fit = if off <= glb.bin.len() {
        ((glb.bin.len() - off) / stride).saturating_add(1)
    } else {
        0
    };
    let max_by_cap = MAX_GLB_ACCESSOR_ELEMENTS / nc.max(1);
    let count = raw_count.min(max_fit).min(max_by_cap);
    Some(AccessorSlice::View {
        count,
        off,
        stride,
        elem_sz,
        ct,
        nc,
    })
}

pub fn read_accessor_f32(glb: &GlbDoc, acc_idx: usize) -> Vec<f32> {
    let Some(slice) = prepare_accessor_slice(glb, acc_idx, 5126, None) else {
        return Vec::new();
    };
    match slice {
        AccessorSlice::ZeroFill(len) => vec![0.0; len],
        AccessorSlice::View { count, off, stride, elem_sz, ct, nc } => {
            let mut out = Vec::with_capacity(count.saturating_mul(nc));
            for i in 0..count {
                let Some(base) = i.checked_mul(stride).and_then(|d| off.checked_add(d)) else {
                    break;
                };
                for c in 0..nc {
                    let Some(p) = c.checked_mul(elem_sz).and_then(|d| base.checked_add(d)) else {
                        out.push(0.0);
                        continue;
                    };
                    if p.saturating_add(elem_sz) > glb.bin.len() {
                        out.push(0.0);
                        continue;
                    }
                    let val = match ct {
                        5126 => f32::from_le_bytes(glb.bin[p..p + 4].try_into().unwrap()),
                        5125 => u32::from_le_bytes(glb.bin[p..p + 4].try_into().unwrap()) as f32,
                        5123 => u16::from_le_bytes(glb.bin[p..p + 2].try_into().unwrap()) as f32,
                        5122 => i16::from_le_bytes(glb.bin[p..p + 2].try_into().unwrap()) as f32,
                        5121 => glb.bin[p] as f32,
                        5120 => (glb.bin[p] as i8) as f32,
                        _ => 0.0,
                    };
                    out.push(val);
                }
            }
            out
        }
    }
}

pub fn read_accessor_u32(glb: &GlbDoc, acc_idx: usize) -> Vec<u32> {
    let Some(slice) = prepare_accessor_slice(glb, acc_idx, 5125, Some(1)) else {
        return Vec::new();
    };
    match slice {
        AccessorSlice::ZeroFill(len) => vec![0; len],
        AccessorSlice::View { count, off, stride, elem_sz, ct, .. } => {
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let Some(p) = i.checked_mul(stride).and_then(|d| off.checked_add(d)) else {
                    break;
                };
                if p.saturating_add(elem_sz) > glb.bin.len() {
                    out.push(0);
                    continue;
                }
                let v = match ct {
                    5125 => u32::from_le_bytes(glb.bin[p..p + 4].try_into().unwrap()),
                    5123 => u16::from_le_bytes(glb.bin[p..p + 2].try_into().unwrap()) as u32,
                    5121 => glb.bin[p] as u32,
                    _ => 0,
                };
                out.push(v);
            }
            out
        }
    }
}

/// Bilinearly sample exact terrain Y height on the `Terrain` grid mesh (matching `scene_compose.py`).
pub fn sample_terrain_height(glb: &GlbDoc, x: f32, z: f32) -> Option<f32> {
    let meshes = glb.doc.get("meshes")?.as_array()?;
    let t_mesh = meshes
        .iter()
        .find(|m| m.get("name").and_then(|n| n.as_str()).unwrap_or("").to_ascii_lowercase().contains("terrain"))
        .or_else(|| meshes.first())?;
    let prim = t_mesh.get("primitives")?.as_array()?.first()?;
    let pos_idx = prim.get("attributes")?.get("POSITION")?.as_u64()? as usize;
    let pos = read_accessor_f32(glb, pos_idx);
    let n_verts = pos.len() / 3;
    if n_verts < 4 {
        return None;
    }
    let side = (n_verts as f64).sqrt().round() as usize;
    if side * side == n_verts && side >= 2 {
        let x0 = pos[0];
        let x1 = pos[(side - 1) * 3];
        let z0 = pos[2];
        let z1 = pos[((side - 1) * side) * 3 + 2];
        let tx = ((x - x0) / (x1 - x0).abs().max(1e-5)).clamp(0.0, 1.0) * (side - 1) as f32;
        let tz = ((z - z0) / (z1 - z0).abs().max(1e-5)).clamp(0.0, 1.0) * (side - 1) as f32;
        let xi = (tx.floor() as usize).min(side - 2);
        let zi = (tz.floor() as usize).min(side - 2);
        let fx = tx - xi as f32;
        let fz = tz - zi as f32;
        let y00 = pos[(zi * side + xi) * 3 + 1];
        let y10 = pos[(zi * side + xi + 1) * 3 + 1];
        let y01 = pos[((zi + 1) * side + xi) * 3 + 1];
        let y11 = pos[((zi + 1) * side + xi + 1) * 3 + 1];
        let top = y00 + (y10 - y00) * fx;
        let bot = y01 + (y11 - y01) * fx;
        return Some(top + (bot - top) * fz);
    }
    // Irregular terrain fallback: nearest XZ vertex
    let mut best_d2 = f32::MAX;
    let mut best_y = 0.0;
    for chunk in pos.as_chunks::<3>().0 {
        let dx = chunk[0] - x;
        let dz = chunk[2] - z;
        let d2 = dx * dx + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_y = chunk[1];
        }
    }
    Some(best_y)
}

#[derive(Debug, Clone, Serialize)]
pub struct ActorCheck {
    pub name: String,
    pub xyz: [f32; 3],
    pub ground_delta_m: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorldAudit {
    pub ok: bool,
    pub kind: String,
    pub grade: String,
    pub bounds_m: [f32; 3],
    pub tris: usize,
    pub meshes: usize,
    pub materials: usize,
    pub out_of_range_pbr: usize,
    pub orphan_nodes: usize,
    pub oob_indices: usize,
    pub non_finite_verts: usize,
    pub degenerate_tris: usize,
    pub walkable_pct: f32,
    pub steep_pct: f32,
    pub water_pct: f32,
    pub actors: usize,
    pub actor_checks: Vec<ActorCheck>,
    pub elapsed_ms: u64,
}

pub fn audit_world_glb(path: &Path) -> Result<WorldAudit> {
    let t0 = Instant::now();
    let glb = parse_glb(path)?;
    let meshes = glb.doc.get("meshes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let nodes = glb.doc.get("nodes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let accs = glb.doc.get("accessors").and_then(|v| v.as_array()).cloned().unwrap_or_default();

    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    let mut total_tris = 0usize;
    let mut oob_indices = 0usize;
    let mut non_finite_verts = 0usize;
    let mut degenerate_tris = 0usize;
    for m in &meshes {
        if let Some(prims) = m.get("primitives").and_then(|p| p.as_array()) {
            for pr in prims {
                let ii_opt = pr.get("indices").and_then(|v| v.as_u64()).map(|u| u as usize);
                let pi_opt = pr.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()).map(|u| u as usize);
                if let Some(ii) = ii_opt
                    && let Some(cnt) = accs.get(ii).and_then(|a| a.get("count")).and_then(|c| c.as_u64())
                {
                    total_tris += (cnt as usize) / 3;
                }
                if let Some(pi) = pi_opt {
                    if let Some(acc) = accs.get(pi)
                        && let (Some(mn), Some(mx)) = (acc.get("min").and_then(|v| v.as_array()), acc.get("max").and_then(|v| v.as_array()))
                        && mn.len() >= 3 && mx.len() >= 3
                    {
                        let vmn = Vec3::new(mn[0].as_f64().unwrap_or(0.0) as f32, mn[1].as_f64().unwrap_or(0.0) as f32, mn[2].as_f64().unwrap_or(0.0) as f32);
                        let vmx = Vec3::new(mx[0].as_f64().unwrap_or(0.0) as f32, mx[1].as_f64().unwrap_or(0.0) as f32, mx[2].as_f64().unwrap_or(0.0) as f32);
                        bmin = bmin.min(vmn);
                        bmax = bmax.max(vmx);
                    }
                    let pos = read_accessor_f32(&glb, pi);
                    let v_cnt = pos.len() / 3;
                    for v in pos.as_chunks::<3>().0 {
                        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                            non_finite_verts += 1;
                        }
                    }
                    if let Some(ii) = ii_opt {
                        let idxs = read_accessor_u32(&glb, ii);
                        for tri in idxs.as_chunks::<3>().0 {
                            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                            if a >= v_cnt || b >= v_cnt || c >= v_cnt {
                                oob_indices += 1;
                            } else {
                                let p0 = Vec3::new(pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2]);
                                let p1 = Vec3::new(pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]);
                                let p2 = Vec3::new(pos[c * 3], pos[c * 3 + 1], pos[c * 3 + 2]);
                                if (p1 - p0).cross(p2 - p0).length_squared() < 1e-12 {
                                    degenerate_tris += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Parallel walkability & water coverage computation on Terrain vertices/normals!
    let mut walkable_pct = 100.0f32;
    let mut steep_pct = 0.0f32;
    let mut water_pct = 0.0f32;

    let water_y = meshes
        .iter()
        .find(|m| {
            let n = m.get("name").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
            n == "water" || n == "lava"
        })
        .and_then(|m| m.get("primitives")?.as_array()?.first()?.get("attributes")?.get("POSITION")?.as_u64())
        .and_then(|pi| accs.get(pi as usize)?.get("min")?.as_array()?.get(1)?.as_f64())
        .map(|y| y as f32);

    if let Some(tm) = meshes.iter().find(|m| m.get("name").and_then(|v| v.as_str()).unwrap_or("").eq_ignore_ascii_case("terrain"))
        && let Some(pr) = tm.get("primitives").and_then(|p| p.as_array()).and_then(|a| a.first())
        && let Some(attrs) = pr.get("attributes")
        && let (Some(pi), Some(ni)) = (attrs.get("POSITION").and_then(|v| v.as_u64()), attrs.get("NORMAL").and_then(|v| v.as_u64()))
    {
        let pos = read_accessor_f32(&glb, pi as usize);
        let nrm = read_accessor_f32(&glb, ni as usize);
        let count = (pos.len() / 3).min(nrm.len() / 3).max(1);
        let (dry, walk, steep, wet) = (0..count)
            .into_par_iter()
            .fold(
                || (0usize, 0usize, 0usize, 0usize),
                |(mut d, mut w, mut s, mut wt), idx| {
                    let y = pos[idx * 3 + 1];
                    let ny = nrm[idx * 3 + 1];
                    if let Some(wy) = water_y && y < wy {
                        wt += 1;
                    } else {
                        d += 1;
                        if ny >= 0.866 {
                            w += 1; // < 30 deg slope
                        } else if ny < 0.707 {
                            s += 1; // > 45 deg slope
                        }
                    }
                    (d, w, s, wt)
                },
            )
            .reduce(
                || (0, 0, 0, 0),
                |(d1, w1, s1, wt1), (d2, w2, s2, wt2)| (d1 + d2, w1 + w2, s1 + s2, wt1 + wt2),
            );
        water_pct = ((wet as f32 / count as f32) * 1000.0).round() / 10.0;
        let dry_den = dry.max(1) as f32;
        walkable_pct = ((walk as f32 / dry_den) * 1000.0).round() / 10.0;
        steep_pct = ((steep as f32 / dry_den) * 1000.0).round() / 10.0;
    }

    // Read sidecar `.scene.json` if present, or scan `Actor_*` nodes!
    let mut actor_checks = Vec::new();
    let sc_path = path.with_extension("scene.json");
    if sc_path.is_file()
        && let Ok(txt) = std::fs::read_to_string(&sc_path)
        && let Ok(sdoc) = serde_json::from_str::<Value>(&txt)
        && let Some(arr) = sdoc.get("actors").and_then(|v| v.as_array())
    {
        for a in arr {
            let nm = a.get("name").and_then(|v| v.as_str()).unwrap_or("actor").to_string();
            let ax = a.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let ay = a.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let az = a.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let gy = sample_terrain_height(&glb, ax, az).unwrap_or(ay);
            actor_checks.push(ActorCheck {
                name: nm,
                xyz: [ax, ay, az],
                ground_delta_m: ((ay - gy) * 1000.0).round() / 1000.0,
            });
        }
    } else {
        for nd in &nodes {
            let nm = nd.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(short) = nm.strip_prefix("Actor_")
                && let Some(tr) = nd.get("translation").and_then(|v| v.as_array())
                && tr.len() >= 3
            {
                let ax = tr[0].as_f64().unwrap_or(0.0) as f32;
                let ay = tr[1].as_f64().unwrap_or(0.0) as f32;
                let az = tr[2].as_f64().unwrap_or(0.0) as f32;
                let gy = sample_terrain_height(&glb, ax, az).unwrap_or(ay);
                actor_checks.push(ActorCheck {
                    name: short.to_string(),
                    xyz: [ax, ay, az],
                    ground_delta_m: ((ay - gy) * 1000.0).round() / 1000.0,
                });
            }
        }
    }

    let bounds_m = if bmin.x <= bmax.x && bmin.is_finite() && bmax.is_finite() {
        let d = bmax - bmin;
        if d.is_finite() {
            [(d.x * 10.0).round() / 10.0, (d.y * 10.0).round() / 10.0, (d.z * 10.0).round() / 10.0]
        } else {
            [0.0, 0.0, 0.0]
        }
    } else {
        [0.0, 0.0, 0.0]
    };
    let is_composed = !actor_checks.is_empty();
    let materials_arr = glb.doc.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_of_range_pbr = 0usize;
    for mat in &materials_arr {
        if let Some(pbr) = mat.get("pbrMetallicRoughness") {
            for key in ["roughnessFactor", "metallicFactor"] {
                if let Some(v) = pbr.get(key).and_then(|x| x.as_f64())
                    && (!v.is_finite() || !(0.0..=1.0).contains(&v))
                {
                    out_of_range_pbr += 1;
                }
            }
            if let Some(bc) = pbr.get("baseColorFactor").and_then(|x| x.as_array()) {
                for ch in bc {
                    if let Some(v) = ch.as_f64()
                        && (!v.is_finite() || !(0.0..=1.0).contains(&v))
                    {
                        out_of_range_pbr += 1;
                    }
                }
            }
        }
    }
    let scene_roots: std::collections::HashSet<usize> = glb
        .doc
        .get("scenes")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|sc| sc.get("nodes"))
        .and_then(|v| v.as_array())
        .map(|ns| ns.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
        .unwrap_or_default();
    let mut child_nodes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for nd in &nodes {
        if let Some(cs) = nd.get("children").and_then(|v| v.as_array()) {
            for c in cs {
                if let Some(idx) = c.as_u64() {
                    child_nodes.insert(idx as usize);
                }
            }
        }
    }
    let orphan_nodes = (0..nodes.len())
        .filter(|i| !scene_roots.contains(i) && !child_nodes.contains(i))
        .count();

    let ok = !meshes.is_empty()
        && total_tris > 0
        && bounds_m.iter().all(|v| v.is_finite())
        && out_of_range_pbr == 0
        && oob_indices == 0
        && non_finite_verts == 0;
    Ok(WorldAudit {
        ok,
        kind: if is_composed { "composed" } else { "world" }.to_string(),
        grade: if is_composed { "COMPOSED" } else { "WORLD" }.to_string(),
        bounds_m,
        tris: total_tris,
        meshes: meshes.len(),
        materials: materials_arr.len(),
        out_of_range_pbr,
        orphan_nodes,
        oob_indices,
        non_finite_verts,
        degenerate_tris,
        walkable_pct,
        steep_pct,
        water_pct,
        actors: actor_checks.len(),
        actor_checks,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

#[derive(Debug, Clone)]
pub struct ActorPlacement {
    pub name: String,
    pub glb: std::path::PathBuf,
    pub x: f32,
    pub z: f32,
    pub yaw_deg: f32,
    pub scale: f32,
}

fn remap_index_field(obj: &mut Map<String, Value>, key: &str, off: usize) {
    if let Some(v) = obj.get(key).and_then(|x| x.as_u64()) {
        obj.insert(key.to_string(), json!(v as usize + off));
    }
}

fn compute_actor_y_bounds(glb: &GlbDoc) -> (f32, f32) {
    let accs = glb.doc.get("accessors").and_then(|v| v.as_array());
    let meshes = glb.doc.get("meshes").and_then(|v| v.as_array());
    let (Some(accs), Some(meshes)) = (accs, meshes) else {
        return (0.0, 1.7);
    };
    let mut mn_y = f32::MAX;
    let mut mx_y = f32::MIN;
    for m in meshes {
        if let Some(prims) = m.get("primitives").and_then(|v| v.as_array()) {
            for pr in prims {
                if let Some(pi) = pr.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64())
                    && let Some(acc) = accs.get(pi as usize)
                    && let (Some(mn), Some(mx)) = (acc.get("min").and_then(|v| v.as_array()), acc.get("max").and_then(|v| v.as_array()))
                    && mn.len() >= 2 && mx.len() >= 2
                {
                    mn_y = mn_y.min(mn[1].as_f64().unwrap_or(0.0) as f32);
                    mx_y = mx_y.max(mx[1].as_f64().unwrap_or(0.0) as f32);
                }
            }
        }
    }
    if mn_y <= mx_y { (mn_y, mx_y) } else { (0.0, 1.7) }
}

/// Lossless pure-Rust glTF 2.0 scene composer grounding rigged/textured actors onto `Terrain`.
pub fn compose_scene_glb(world_glb: &Path, placements: &[ActorPlacement], out_glb: &Path) -> Result<Value> {
    let t0 = Instant::now();
    let base = parse_glb(world_glb)?;
    let mut bin = base.bin.clone();
    let mut doc = base.doc.clone();

    let mut out_bvs = doc.get("bufferViews").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_accs = doc.get("accessors").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_imgs = doc.get("images").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_samps = doc.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_texs = doc.get("textures").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_mats = doc.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_meshes = doc.get("meshes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_skins = doc.get("skins").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out_nodes = doc.get("nodes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut anim_by_name: BTreeMap<String, Value> = BTreeMap::new();
    let mut anon_anims: Vec<Value> = Vec::new();
    for a in doc.get("animations").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let nm = a.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if nm.is_empty() {
            anon_anims.push(a);
        } else {
            anim_by_name.insert(nm, a);
        }
    }

    let mut scene_roots: Vec<usize> = doc
        .get("scenes").and_then(|s| s.as_array()).and_then(|a| a.first())
        .and_then(|s| s.get("nodes")).and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
        .unwrap_or_else(|| (0..out_nodes.len()).collect());

    // Decode all actor GLBs in parallel via `rayon`!
    let parsed_actors: Vec<GlbDoc> = placements
        .par_iter()
        .map(|pl| parse_glb(&pl.glb))
        .collect::<Result<Vec<_>>>()?;

    let mut actors_meta = Vec::with_capacity(placements.len());
    for (idx, (pl, ag)) in placements.iter().zip(parsed_actors).enumerate() {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let bin_off = bin.len();
        bin.extend_from_slice(&ag.bin);

        let bv_off = out_bvs.len();
        let acc_off = out_accs.len();
        let img_off = out_imgs.len();
        let samp_off = out_samps.len();
        let tex_off = out_texs.len();
        let mat_off = out_mats.len();
        let mesh_off = out_meshes.len();
        let skin_off = out_skins.len();
        let node_off = out_nodes.len();

        for mut bv in ag.doc.get("bufferViews").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = bv.as_object_mut() {
                m.insert("buffer".to_string(), json!(0));
                let bo = m.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                m.insert("byteOffset".to_string(), json!(bo + bin_off));
            }
            out_bvs.push(bv);
        }
        for mut acc in ag.doc.get("accessors").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = acc.as_object_mut() {
                remap_index_field(m, "bufferView", bv_off);
                if let Some(sp) = m.get_mut("sparse").and_then(|v| v.as_object_mut()) {
                    if let Some(iobj) = sp.get_mut("indices").and_then(|v| v.as_object_mut()) {
                        remap_index_field(iobj, "bufferView", bv_off);
                    }
                    if let Some(vobj) = sp.get_mut("values").and_then(|v| v.as_object_mut()) {
                        remap_index_field(vobj, "bufferView", bv_off);
                    }
                }
            }
            out_accs.push(acc);
        }
        for mut img in ag.doc.get("images").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = img.as_object_mut() {
                remap_index_field(m, "bufferView", bv_off);
            }
            out_imgs.push(img);
        }
        out_samps.extend(ag.doc.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default());
        for mut tex in ag.doc.get("textures").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = tex.as_object_mut() {
                remap_index_field(m, "source", img_off);
                remap_index_field(m, "sampler", samp_off);
            }
            out_texs.push(tex);
        }
        for mut mat in ag.doc.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = mat.as_object_mut() {
                if let Some(pbr) = m.get_mut("pbrMetallicRoughness").and_then(|v| v.as_object_mut()) {
                    for slot in ["baseColorTexture", "metallicRoughnessTexture"] {
                        if let Some(to) = pbr.get_mut(slot).and_then(|v| v.as_object_mut()) {
                            remap_index_field(to, "index", tex_off);
                        }
                    }
                }
                for slot in ["normalTexture", "occlusionTexture", "emissiveTexture"] {
                    if let Some(to) = m.get_mut(slot).and_then(|v| v.as_object_mut()) {
                        remap_index_field(to, "index", tex_off);
                    }
                }
            }
            out_mats.push(mat);
        }
        for mut ms in ag.doc.get("meshes").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = ms.as_object_mut() {
                let nm = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if !nm.is_empty() {
                    m.insert("name".to_string(), json!(format!("actor{idx}_{}:{nm}", pl.name)));
                }
                if let Some(prims) = m.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                    for pr in prims {
                        if let Some(pm) = pr.as_object_mut() {
                            remap_index_field(pm, "indices", acc_off);
                            remap_index_field(pm, "material", mat_off);
                            if let Some(attrs) = pm.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                                for (_, val) in attrs.iter_mut() {
                                    if let Some(u) = val.as_u64() {
                                        *val = json!(u as usize + acc_off);
                                    }
                                }
                            }
                            if let Some(targs) = pm.get_mut("targets").and_then(|v| v.as_array_mut()) {
                                for tg in targs {
                                    if let Some(tm) = tg.as_object_mut() {
                                        for (_, val) in tm.iter_mut() {
                                            if let Some(u) = val.as_u64() {
                                                *val = json!(u as usize + acc_off);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out_meshes.push(ms);
        }
        for mut sk in ag.doc.get("skins").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            if let Some(m) = sk.as_object_mut() {
                remap_index_field(m, "inverseBindMatrices", acc_off);
                remap_index_field(m, "skeleton", node_off);
                if let Some(jts) = m.get_mut("joints").and_then(|v| v.as_array_mut()) {
                    for j in jts {
                        if let Some(u) = j.as_u64() {
                            *j = json!(u as usize + node_off);
                        }
                    }
                }
            }
            out_skins.push(sk);
        }
        let src_nodes = ag.doc.get("nodes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        for mut nd in src_nodes.iter().cloned() {
            if let Some(m) = nd.as_object_mut() {
                remap_index_field(m, "mesh", mesh_off);
                remap_index_field(m, "skin", skin_off);
                if let Some(chs) = m.get_mut("children").and_then(|v| v.as_array_mut()) {
                    for c in chs {
                        if let Some(u) = c.as_u64() {
                            *c = json!(u as usize + node_off);
                        }
                    }
                }
            }
            out_nodes.push(nd);
        }
        let src_roots: Vec<usize> = ag.doc
            .get("scenes").and_then(|v| v.as_array()).and_then(|a| a.first())
            .and_then(|s| s.get("nodes")).and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize + node_off)).collect())
            .unwrap_or_default();

        for anim in ag.doc.get("animations").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
            let mut samps = anim.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            for s in &mut samps {
                if let Some(m) = s.as_object_mut() {
                    remap_index_field(m, "input", acc_off);
                    remap_index_field(m, "output", acc_off);
                }
            }
            let mut chans = anim.get("channels").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            for c in &mut chans {
                if let Some(tgt) = c.get_mut("target").and_then(|v| v.as_object_mut()) {
                    remap_index_field(tgt, "node", node_off);
                }
            }
            let aname = anim.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if !aname.is_empty() && let Some(existing) = anim_by_name.get_mut(&aname) {
                let samp_base = existing.get("samplers").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
                for c in &mut chans {
                    if let Some(m) = c.as_object_mut() {
                        remap_index_field(m, "sampler", samp_base);
                    }
                }
                if let Some(es) = existing.get_mut("samplers").and_then(|v| v.as_array_mut()) {
                    es.extend(samps);
                }
                if let Some(ec) = existing.get_mut("channels").and_then(|v| v.as_array_mut()) {
                    ec.extend(chans);
                }
            } else {
                let mut na = json!({"samplers": samps, "channels": chans});
                if !aname.is_empty() {
                    na.as_object_mut().unwrap().insert("name".to_string(), json!(aname.clone()));
                    anim_by_name.insert(aname, na);
                } else {
                    anon_anims.push(na);
                }
            }
        }

        let ground_y = sample_terrain_height(&base, pl.x, pl.z).unwrap_or(0.0);
        let (min_y, max_y) = compute_actor_y_bounds(&ag);
        let sc = pl.scale.max(0.05);
        let a_h = ((max_y - min_y) * sc).max(0.2);
        let tx_y = ground_y - min_y * sc;
        let q = Quat::from_rotation_y(pl.yaw_deg.to_radians());
        let wrapper = json!({
            "name": format!("Actor_{}", pl.name),
            "translation": [pl.x, tx_y, pl.z],
            "rotation": [q.x, q.y, q.z, q.w],
            "scale": [sc, sc, sc],
            "children": src_roots,
        });
        let w_idx = out_nodes.len();
        out_nodes.push(wrapper);
        scene_roots.push(w_idx);
        actors_meta.push(json!({
            "name": pl.name,
            "glb": pl.glb,
            "x": pl.x,
            "y": ground_y,
            "z": pl.z,
            "yaw_deg": pl.yaw_deg,
            "scale": sc,
            "height_m": (a_h * 1000.0).round() / 1000.0,
            "focus_xyz": [pl.x, ground_y + a_h * 0.52, pl.z],
        }));
    }

    let mut out_anims: Vec<Value> = anim_by_name.into_values().collect();
    out_anims.extend(anon_anims);
    let m = doc.as_object_mut().unwrap();
    m.insert("buffers".to_string(), json!([{"byteLength": bin.len()}]));
    m.insert("scenes".to_string(), json!([{"name": "World", "nodes": scene_roots}]));
    for (k, arr) in [
        ("bufferViews", out_bvs), ("accessors", out_accs), ("images", out_imgs),
        ("samplers", out_samps), ("textures", out_texs), ("materials", out_mats),
        ("meshes", out_meshes), ("skins", out_skins), ("nodes", out_nodes),
        ("animations", out_anims),
    ] {
        if arr.is_empty() {
            m.remove(k);
        } else {
            m.insert(k.to_string(), Value::Array(arr));
        }
    }
    write_glb(out_glb, &doc, &bin)?;

    let sc_json = json!({
        "ok": true,
        "glb": out_glb,
        "world_glb": world_glb,
        "actors": actors_meta,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
    });
    std::fs::write(out_glb.with_extension("scene.json"), serde_json::to_string_pretty(&sc_json)?)?;
    Ok(sc_json)
}
