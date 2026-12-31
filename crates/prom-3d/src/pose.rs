//! Fast glTF 2.0 skeletal animation & pose evaluator (`glam` + `rayon`).

use std::collections::HashSet;

use glam::{Mat4, Quat, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::glb::{GlbDoc, read_accessor_f32};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimSampler {
    pub inputs: Vec<f32>,
    pub outputs: Vec<f32>,
    pub interpolation: String,
    pub target_node: usize,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    pub samplers: Vec<AnimSampler>,
}

#[derive(Debug, Clone)]
pub struct Skin {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

/// Extract all skeletal animation clips from a parsed `GlbDoc`.
pub fn load_clips(glb: &GlbDoc) -> Vec<AnimClip> {
    let Some(anims) = glb.doc.get("animations").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    anims
        .iter()
        .enumerate()
        .map(|(idx, anim)| {
            let name = anim
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("clip_{idx}"));
            let gltf_samplers = anim
                .get("samplers")
                .and_then(|v| v.as_array())
                .map(|a| a.as_slice())
                .unwrap_or(&[]);
            let channels = anim
                .get("channels")
                .and_then(|v| v.as_array())
                .map(|a| a.as_slice())
                .unwrap_or(&[]);

            let mut samplers = Vec::with_capacity(channels.len());
            let mut max_t = 0.0f32;
            for ch in channels {
                let Some(target) = ch.get("target") else {
                    continue;
                };
                let Some(target_node) = target.get("node").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(path) = target.get("path").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(s_idx) = ch.get("sampler").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(samp) = gltf_samplers.get(s_idx as usize) else {
                    continue;
                };
                let Some(in_acc) = samp.get("input").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(out_acc) = samp.get("output").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let interp = samp
                    .get("interpolation")
                    .and_then(|v| v.as_str())
                    .unwrap_or("LINEAR")
                    .to_string();
                let inputs = read_accessor_f32(glb, in_acc as usize);
                if let Some(&last) = inputs.last() {
                    max_t = max_t.max(last);
                }
                let outputs = read_accessor_f32(glb, out_acc as usize);
                samplers.push(AnimSampler {
                    inputs,
                    outputs,
                    interpolation: interp,
                    target_node: target_node as usize,
                    path: path.to_string(),
                });
            }
            AnimClip {
                name,
                duration: max_t.max(1e-4),
                samplers,
            }
        })
        .collect()
}

/// Extract all glTF skins (joint lists + column-major `inverseBindMatrices`).
pub fn load_skins(glb: &GlbDoc) -> Vec<Skin> {
    let Some(skins) = glb.doc.get("skins").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    skins
        .iter()
        .enumerate()
        .map(|(idx, skin)| {
            let name = skin
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("skin_{idx}"));
            let joints: Vec<usize> = skin
                .get("joints")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let ibm_raw = skin
                .get("inverseBindMatrices")
                .and_then(|v| v.as_u64())
                .map(|acc| read_accessor_f32(glb, acc as usize))
                .unwrap_or_default();
            let mut inverse_bind_matrices = Vec::with_capacity(joints.len());
            for j in 0..joints.len() {
                let off = j * 16;
                if off + 16 <= ibm_raw.len() {
                    inverse_bind_matrices.push(Mat4::from_cols_slice(&ibm_raw[off..off + 16]));
                } else {
                    inverse_bind_matrices.push(Mat4::IDENTITY);
                }
            }
            Skin {
                name,
                joints,
                inverse_bind_matrices,
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Trs {
    t: Vec3,
    r: Quat,
    s: Vec3,
    matrix: Option<Mat4>,
}

fn node_rest_trs(node: &Value) -> Trs {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array())
        && m.len() == 16
    {
        let mut vals = [0.0f32; 16];
        for (i, v) in m.iter().enumerate() {
            vals[i] = v.as_f64().unwrap_or(0.0) as f32;
        }
        let mat = Mat4::from_cols_array(&vals);
        let (s, r, t) = mat.to_scale_rotation_translation();
        return Trs {
            t,
            r,
            s,
            matrix: Some(mat),
        };
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            safe_normalize_quat(Quat::from_xyzw(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
                a[3].as_f64().unwrap_or(1.0) as f32,
            ))
        })
        .unwrap_or(Quat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Vec3::ONE);
    Trs {
        t,
        r,
        s,
        matrix: None,
    }
}

fn safe_normalize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn find_keyframe_bracket(inputs: &[f32], t: f32) -> (usize, usize, f32) {
    if inputs.is_empty() {
        return (0, 0, 0.0);
    }
    let t = if t.is_finite() { t } else { 0.0 };
    if t <= inputs[0] || inputs.len() == 1 {
        return (0, 0, 0.0);
    }
    let last = inputs.len() - 1;
    if t >= inputs[last] {
        return (last, last, 0.0);
    }
    let hi = inputs.partition_point(|&x| x <= t).clamp(1, last);
    let lo = hi - 1;
    let dt = (inputs[hi] - inputs[lo]).max(1e-6);
    let alpha = ((t - inputs[lo]) / dt).clamp(0.0, 1.0);
    (lo, hi, alpha)
}

fn sample_vec3(samp: &AnimSampler, lo: usize, hi: usize, alpha: f32) -> Option<Vec3> {
    let stride = if samp.interpolation == "CUBICSPLINE" { 9 } else { 3 };
    let val_off = if samp.interpolation == "CUBICSPLINE" { 3 } else { 0 };
    let i0 = lo * stride + val_off;
    let i1 = hi * stride + val_off;
    if i0 + 3 > samp.outputs.len() || i1 + 3 > samp.outputs.len() {
        return None;
    }
    let v0 = Vec3::from_slice(&samp.outputs[i0..i0 + 3]);
    if samp.interpolation == "STEP" || lo == hi {
        return Some(v0);
    }
    let v1 = Vec3::from_slice(&samp.outputs[i1..i1 + 3]);
    Some(v0.lerp(v1, alpha))
}

fn sample_quat(samp: &AnimSampler, lo: usize, hi: usize, alpha: f32) -> Option<Quat> {
    let stride = if samp.interpolation == "CUBICSPLINE" { 12 } else { 4 };
    let val_off = if samp.interpolation == "CUBICSPLINE" { 4 } else { 0 };
    let i0 = lo * stride + val_off;
    let i1 = hi * stride + val_off;
    if i0 + 4 > samp.outputs.len() || i1 + 4 > samp.outputs.len() {
        return None;
    }
    let q0 = safe_normalize_quat(Quat::from_slice(&samp.outputs[i0..i0 + 4]));
    if samp.interpolation == "STEP" || lo == hi {
        return Some(q0);
    }
    let q1 = safe_normalize_quat(Quat::from_slice(&samp.outputs[i1..i1 + 4]));
    Some(q0.slerp(q1, alpha))
}

/// Evaluate world transform matrices for every node in `glb` at `t_sec` on `clip_idx`.
pub fn evaluate_pose(glb: &GlbDoc, clip_idx: usize, t_sec: f32) -> Vec<Mat4> {
    let clips = load_clips(glb);
    evaluate_pose_with_clip(glb, clips.get(clip_idx), t_sec)
}

/// Fast zero-allocation-per-call pose evaluation given preloaded `AnimClip`.
pub fn evaluate_pose_with_clip(glb: &GlbDoc, clip: Option<&AnimClip>, t_sec: f32) -> Vec<Mat4> {
    let Some(nodes) = glb.doc.get("nodes").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let n = nodes.len();
    let mut trs: Vec<Trs> = nodes.iter().map(node_rest_trs).collect();
    let mut animated = vec![false; n];

    if let Some(clip) = clip {
        let t = if clip.duration > 0.0 {
            t_sec.rem_euclid(clip.duration)
        } else {
            0.0
        };
        for samp in &clip.samplers {
            if samp.target_node >= n || samp.inputs.is_empty() {
                continue;
            }
            let (lo, hi, alpha) = find_keyframe_bracket(&samp.inputs, t);
            match samp.path.as_str() {
                "translation" => {
                    if let Some(v) = sample_vec3(samp, lo, hi, alpha) {
                        trs[samp.target_node].t = v;
                        animated[samp.target_node] = true;
                    }
                }
                "rotation" => {
                    if let Some(q) = sample_quat(samp, lo, hi, alpha) {
                        trs[samp.target_node].r = q;
                        animated[samp.target_node] = true;
                    }
                }
                "scale" => {
                    if let Some(s) = sample_vec3(samp, lo, hi, alpha) {
                        trs[samp.target_node].s = s;
                        animated[samp.target_node] = true;
                    }
                }
                _ => {}
            }
        }
    }

    let local: Vec<Mat4> = trs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            if !animated[i] && let Some(m) = x.matrix {
                m
            } else {
                Mat4::from_scale_rotation_translation(x.s, x.r, x.t)
            }
        })
        .collect();

    let mut world = vec![Mat4::IDENTITY; n];
    let mut has_parent = vec![false; n];
    for node in nodes {
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for c in children {
                if let Some(ci) = c.as_u64()
                    && (ci as usize) < n
                {
                    has_parent[ci as usize] = true;
                }
            }
        }
    }

    let mut roots: Vec<usize> = (0..n).filter(|&i| !has_parent[i]).collect();
    if roots.is_empty() && n > 0 {
        roots.push(0);
    }

    let mut visited = HashSet::with_capacity(n);
    let mut stack: Vec<(usize, Mat4)> = Vec::with_capacity(n);
    for r in roots {
        stack.push((r, Mat4::IDENTITY));
    }
    while let Some((idx, parent_m)) = stack.pop() {
        if idx >= n || !visited.insert(idx) {
            continue;
        }
        let wm = parent_m * local[idx];
        world[idx] = wm;
        if let Some(children) = nodes[idx].get("children").and_then(|v| v.as_array()) {
            for c in children {
                if let Some(ci) = c.as_u64() {
                    stack.push((ci as usize, wm));
                }
            }
        }
    }
    world
}

/// Compute palette skinning matrices (`world[joint] * ibm`).
pub fn compute_skin_matrices(skin: &Skin, world_mats: &[Mat4]) -> Vec<Mat4> {
    skin.joints
        .iter()
        .enumerate()
        .map(|(j_idx, &node_idx)| {
            let wm = world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
            let ibm = skin
                .inverse_bind_matrices
                .get(j_idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            wm * ibm
        })
        .collect()
}

/// Parallel CPU linear-blend skinning of vertex positions (`3 * N` floats).
pub fn skin_positions_rayon(
    positions: &[f32],
    joints: &[u32],
    weights: &[f32],
    skin_mats: &[Mat4],
) -> Vec<f32> {
    let nv = positions.len() / 3;
    let mut out = vec![0.0f32; nv * 3];
    out.par_chunks_mut(3).enumerate().for_each(|(i, dst)| {
        let p = Vec3::new(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
        let j_off = i * 4;
        let w_off = i * 4;
        let mut accum = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for k in 0..4 {
            let w = *weights.get(w_off + k).unwrap_or(&0.0);
            if w <= 1e-6 {
                continue;
            }
            let j = *joints.get(j_off + k).unwrap_or(&0) as usize;
            let m = skin_mats.get(j).copied().unwrap_or(Mat4::IDENTITY);
            accum += m.transform_point3(p) * w;
            w_sum += w;
        }
        let final_p = if w_sum > 1e-5 { accum } else { p };
        dst[0] = final_p.x;
        dst[1] = final_p.y;
        dst[2] = final_p.z;
    });
    out
}
