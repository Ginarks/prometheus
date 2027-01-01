//! Procedural multi-biome terrain & hydraulic erosion GLB generator (`rayon` + `png_enc`).
//!
//! 100% schema-compatible with `.gintools/world_gen.py` (`1.0 unit = 1.0 m`, `"Terrain"` +
//! `"Water"`/`"Lava"` nodes, embedded albedo PNG texture, and `.world.json` sidecar).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::glb::write_glb;
use crate::png_enc::encode_rgb_png;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomeSpec {
    pub name: String,
    pub water_level: f32,
    pub max_height_m: f32,
    pub island_falloff: bool,
    pub low_rgb: [u8; 3],
    pub mid_rgb: [u8; 3],
    pub high_rgb: [u8; 3],
    pub peak_rgb: [u8; 3],
    pub rock_rgb: [u8; 3],
    pub water_rgb: [u8; 3],
    pub is_lava: bool,
}

pub fn biomes() -> Vec<BiomeSpec> {
    vec![
        BiomeSpec {
            name: "island".into(),
            water_level: 0.24,
            max_height_m: 10.5,
            island_falloff: true,
            low_rgb: [226, 204, 148],
            mid_rgb: [68, 146, 60],
            high_rgb: [58, 128, 52],
            peak_rgb: [108, 152, 72],
            rock_rgb: [120, 114, 98],
            water_rgb: [28, 154, 188],
            is_lava: false,
        },
        BiomeSpec {
            name: "temperate".into(),
            water_level: 0.18,
            max_height_m: 12.0,
            island_falloff: true,
            low_rgb: [188, 174, 126],
            mid_rgb: [74, 138, 62],
            high_rgb: [56, 108, 48],
            peak_rgb: [132, 132, 128],
            rock_rgb: [106, 102, 94],
            water_rgb: [32, 120, 168],
            is_lava: false,
        },
        BiomeSpec {
            name: "alpine".into(),
            water_level: 0.16,
            max_height_m: 19.0,
            island_falloff: true,
            low_rgb: [126, 134, 114],
            mid_rgb: [64, 102, 68],
            high_rgb: [118, 122, 124],
            peak_rgb: [236, 242, 248],
            rock_rgb: [96, 100, 108],
            water_rgb: [34, 130, 178],
            is_lava: false,
        },
        BiomeSpec {
            name: "desert".into(),
            water_level: 0.08,
            max_height_m: 11.0,
            island_falloff: false,
            low_rgb: [218, 184, 128],
            mid_rgb: [210, 166, 104],
            high_rgb: [188, 134, 82],
            peak_rgb: [164, 106, 66],
            rock_rgb: [142, 96, 68],
            water_rgb: [42, 152, 158],
            is_lava: false,
        },
        BiomeSpec {
            name: "volcanic".into(),
            water_level: 0.16,
            max_height_m: 16.5,
            island_falloff: true,
            low_rgb: [58, 52, 48],
            mid_rgb: [68, 58, 52],
            high_rgb: [82, 64, 56],
            peak_rgb: [198, 86, 36],
            rock_rgb: [46, 42, 44],
            water_rgb: [242, 92, 22],
            is_lava: true,
        },
        BiomeSpec {
            name: "forest".into(),
            water_level: 0.14,
            max_height_m: 9.5,
            island_falloff: false,
            low_rgb: [132, 124, 84],
            mid_rgb: [44, 108, 46],
            high_rgb: [36, 86, 40],
            peak_rgb: [72, 106, 58],
            rock_rgb: [94, 92, 86],
            water_rgb: [36, 114, 148],
            is_lava: false,
        },
        BiomeSpec {
            name: "cyber".into(),
            water_level: 0.18,
            max_height_m: 12.5,
            island_falloff: true,
            low_rgb: [26, 34, 52],
            mid_rgb: [36, 54, 82],
            high_rgb: [54, 82, 122],
            peak_rgb: [82, 212, 242],
            rock_rgb: [44, 48, 66],
            water_rgb: [24, 188, 226],
            is_lava: false,
        },
    ]
}

pub fn biome_by_name(name: &str) -> Option<BiomeSpec> {
    let key = name.trim().to_ascii_lowercase();
    biomes().into_iter().find(|b| b.name == key)
}

#[inline]
fn hash2(ix: i32, iy: i32, seed: u64) -> f32 {
    let mut x = (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / 16_777_216.0
}

#[inline]
fn value_noise(x: f32, y: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

#[inline]
fn fbm(x: f32, y: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for oct in 0..octaves {
        sum += amp * value_noise(x * freq, y * freq, seed.wrapping_add(oct as u64 * 1013));
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn sample_grid_bilinear(grid: &[f32], res: usize, fx: f32, fy: f32) -> (f32, f32, f32) {
    let max_idx = (res - 2) as f32;
    let cx = fx.clamp(0.0, max_idx);
    let cy = fy.clamp(0.0, max_idx);
    let ix = cx as usize;
    let iy = cy as usize;
    let u = cx - ix as f32;
    let v = cy - iy as f32;
    let h00 = grid[iy * res + ix];
    let h10 = grid[iy * res + ix + 1];
    let h01 = grid[(iy + 1) * res + ix];
    let h11 = grid[(iy + 1) * res + ix + 1];
    let gx = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
    let gy = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
    let h = h00 * (1.0 - u) * (1.0 - v) + h10 * u * (1.0 - v) + h01 * (1.0 - u) * v + h11 * u * v;
    (h, gx, gy)
}

fn hydraulic_erode(hmap: &mut [f32], res: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x4552_4F44);
    let droplets = (res * res / 2).clamp(2000, 32000);
    let inertia = 0.2f32;
    let capacity_mul = 4.0f32;
    let erode_speed = 0.3f32;
    let deposit_speed = 0.3f32;
    let evaporate = 0.02f32;
    let gravity = 4.0f32;

    for _ in 0..droplets {
        let mut px = rng.gen_range(1.0..(res - 2) as f32);
        let mut py = rng.gen_range(1.0..(res - 2) as f32);
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sediment = 0.0f32;

        for _ in 0..28 {
            let ix = px as usize;
            let iy = py as usize;
            if ix + 1 >= res || iy + 1 >= res {
                break;
            }
            let u = px - ix as f32;
            let v = py - iy as f32;
            let (h_old, gx, gy) = sample_grid_bilinear(hmap, res, px, py);

            dx = dx * inertia - gx * (1.0 - inertia);
            dy = dy * inertia - gy * (1.0 - inertia);
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-6 {
                break;
            }
            dx /= len;
            dy /= len;
            px += dx;
            py += dy;
            if px < 1.0 || px >= (res - 2) as f32 || py < 1.0 || py >= (res - 2) as f32 {
                break;
            }

            let (h_new, _, _) = sample_grid_bilinear(hmap, res, px, py);
            let dh = h_new - h_old;
            let cap = (-dh).max(0.01) * speed * water * capacity_mul;
            if sediment > cap || dh > 0.0 {
                let dep = if dh > 0.0 {
                    dh.min(sediment)
                } else {
                    (sediment - cap) * deposit_speed
                };
                sediment -= dep;
                let idx = iy * res + ix;
                hmap[idx] += dep * (1.0 - u) * (1.0 - v);
                hmap[idx + 1] += dep * u * (1.0 - v);
                hmap[idx + res] += dep * (1.0 - u) * v;
                hmap[idx + res + 1] += dep * u * v;
            } else {
                let ero = ((cap - sediment) * erode_speed).min((-dh).max(0.0));
                sediment += ero;
                let idx = iy * res + ix;
                hmap[idx] -= ero * (1.0 - u) * (1.0 - v);
                hmap[idx + 1] -= ero * u * (1.0 - v);
                hmap[idx + res] -= ero * (1.0 - u) * v;
                hmap[idx + res + 1] -= ero * u * v;
            }

            speed = (speed * speed - dh * gravity).max(0.05).sqrt();
            water *= 1.0 - evaporate;
        }
    }
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ]
}

#[derive(Default)]
struct PropMeshAccum {
    pos: Vec<f32>,
    norm: Vec<f32>,
    idx: Vec<u32>,
    min_p: [f32; 3],
    max_p: [f32; 3],
}

impl PropMeshAccum {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            norm: Vec::new(),
            idx: Vec::new(),
            min_p: [f32::INFINITY; 3],
            max_p: [f32::NEG_INFINITY; 3],
        }
    }

    fn push_vert(&mut self, p: Vec3, n: Vec3) -> u32 {
        let vi = (self.pos.len() / 3) as u32;
        self.pos.extend_from_slice(&[p.x, p.y, p.z]);
        self.norm.extend_from_slice(&[n.x, n.y, n.z]);
        for (i, c) in [p.x, p.y, p.z].iter().enumerate() {
            if *c < self.min_p[i] {
                self.min_p[i] = *c;
            }
            if *c > self.max_p[i] {
                self.max_p[i] = *c;
            }
        }
        vi
    }

    /// Push a counter-clockwise outward triangle with flat face normal matching winding.
    fn push_tri(&mut self, p0: Vec3, p1: Vec3, p2: Vec3) {
        let n = (p1 - p0).cross(p2 - p0).try_normalize().unwrap_or(Vec3::Y);
        let i0 = self.push_vert(p0, n);
        let i1 = self.push_vert(p1, n);
        let i2 = self.push_vert(p2, n);
        self.idx.extend_from_slice(&[i0, i1, i2]);
    }

    /// Push a counter-clockwise outward quad `(p0, p1, p2, p3)`.
    fn push_quad(&mut self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) {
        let n = (p1 - p0).cross(p2 - p0).try_normalize().unwrap_or(Vec3::Y);
        let i0 = self.push_vert(p0, n);
        let i1 = self.push_vert(p1, n);
        let i2 = self.push_vert(p2, n);
        let i3 = self.push_vert(p3, n);
        self.idx.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
    }

    /// Append a closed CCW axis-aligned box rotated by `yaw` around `+Y`, anchored at `base_center`.
    fn append_box(&mut self, base_center: Vec3, hx: f32, hy: f32, hz: f32, yaw: f32) {
        let rot = glam::Mat3::from_rotation_y(yaw);
        let xf = |x: f32, y: f32, z: f32| base_center + rot * Vec3::new(x, y, z);
        let y0 = 0.0;
        let y1 = hy;
        // +Z front
        self.push_quad(xf(-hx, y0, hz), xf(hx, y0, hz), xf(hx, y1, hz), xf(-hx, y1, hz));
        // -Z back
        self.push_quad(xf(hx, y0, -hz), xf(-hx, y0, -hz), xf(-hx, y1, -hz), xf(hx, y1, -hz));
        // +X right
        self.push_quad(xf(hx, y0, hz), xf(hx, y0, -hz), xf(hx, y1, -hz), xf(hx, y1, hz));
        // -X left
        self.push_quad(xf(-hx, y0, -hz), xf(-hx, y0, hz), xf(-hx, y1, hz), xf(-hx, y1, -hz));
        // +Y top
        self.push_quad(xf(-hx, y1, hz), xf(hx, y1, hz), xf(hx, y1, -hz), xf(-hx, y1, -hz));
        // -Y bottom
        self.push_quad(xf(-hx, y0, -hz), xf(hx, y0, -hz), xf(hx, y0, hz), xf(-hx, y0, hz));
    }

    /// Append a closed CCW pitched gable roof anchored at `eave_center`.
    fn append_gable_roof(&mut self, eave_center: Vec3, hx: f32, roof_h: f32, hz: f32, yaw: f32) {
        let rot = glam::Mat3::from_rotation_y(yaw);
        let xf = |x: f32, y: f32, z: f32| eave_center + rot * Vec3::new(x, y, z);
        let fl = xf(-hx, 0.0, -hz);
        let fr = xf(hx, 0.0, -hz);
        let bl = xf(-hx, 0.0, hz);
        let br = xf(hx, 0.0, hz);
        let r0 = xf(0.0, roof_h, -hz);
        let r1 = xf(0.0, roof_h, hz);
        // Slopes (+X and -X)
        self.push_quad(br, fr, r0, r1);
        self.push_quad(fl, bl, r1, r0);
        // Gable ends (+Z and -Z)
        self.push_tri(bl, br, r1);
        self.push_tri(fr, fl, r0);
        // Bottom soffit (-Y)
        self.push_quad(fl, fr, br, bl);
    }

    /// Append a closed CCW cone anchored at `base_center`.
    fn append_cone(&mut self, base_center: Vec3, radius: f32, height: f32, segs: usize) {
        let apex = base_center + Vec3::new(0.0, height, 0.0);
        let tau = std::f32::consts::TAU;
        for i in 0..segs {
            let a0 = -(i as f32) * tau / (segs as f32);
            let a1 = -((i + 1) as f32) * tau / (segs as f32);
            let p0 = base_center + Vec3::new(radius * a0.cos(), 0.0, radius * a0.sin());
            let p1 = base_center + Vec3::new(radius * a1.cos(), 0.0, radius * a1.sin());
            self.push_tri(p0, p1, apex);
            self.push_tri(base_center, p1, p0);
        }
    }
}

fn sample_world_y(hmap: &[f32], res: usize, size_m: f32, max_h: f32, wx: f32, wz: f32) -> f32 {
    let half = size_m * 0.5;
    let u = ((wx + half) / size_m).clamp(0.0, 1.0) * (res - 1) as f32;
    let v = ((wz + half) / size_m).clamp(0.0, 1.0) * (res - 1) as f32;
    let x0 = (u.floor() as usize).min(res - 1);
    let z0 = (v.floor() as usize).min(res - 1);
    let x1 = (x0 + 1).min(res - 1);
    let z1 = (z0 + 1).min(res - 1);
    let fx = u - x0 as f32;
    let fz = v - z0 as f32;
    let h00 = hmap[z0 * res + x0];
    let h10 = hmap[z0 * res + x1];
    let h01 = hmap[z1 * res + x0];
    let h11 = hmap[z1 * res + x1];
    let h0 = h00 + (h10 - h00) * fx;
    let h1 = h01 + (h11 - h01) * fx;
    (h0 + (h1 - h0) * fz) * max_h
}

fn sample_world_slope(
    hmap: &[f32],
    res: usize,
    size_m: f32,
    max_h: f32,
    wx: f32,
    wz: f32,
    step: f32,
) -> f32 {
    let dx = (sample_world_y(hmap, res, size_m, max_h, wx + step, wz)
        - sample_world_y(hmap, res, size_m, max_h, wx - step, wz))
        / (2.0 * step.max(0.1));
    let dz = (sample_world_y(hmap, res, size_m, max_h, wx, wz + step)
        - sample_world_y(hmap, res, size_m, max_h, wx, wz - step))
        / (2.0 * step.max(0.1));
    (dx * dx + dz * dz).sqrt()
}

fn push_padded_bytes(bin: &mut Vec<u8>, bytes: &[u8]) -> (usize, usize) {
    let off = bin.len();
    bin.extend_from_slice(bytes);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    (off, bytes.len())
}

/// Generate a procedural eroded multi-biome world GLB + `.world.json` metadata sidecar.
pub fn generate_world_glb(
    out_glb: &Path,
    biome_name: &str,
    seed: u64,
    size_m: f32,
    grid_res: usize,
    tex_size: usize,
    pad_frac: f32,
) -> Result<Value> {
    let Some(spec) = biome_by_name(biome_name) else {
        bail!("unknown biome '{biome_name}'");
    };
    let t0 = Instant::now();
    let res = grid_res.clamp(16, 512);
    let tex_sz = tex_size.clamp(64, 2048);
    let size_m = if size_m.is_finite() && size_m > 0.0 {
        size_m.clamp(4.0, 2048.0)
    } else {
        64.0
    };
    let _clean_pad = if pad_frac.is_finite() { pad_frac.clamp(0.02, 0.45) } else { 0.14 };
    let half = size_m * 0.5;

    // 1. Parallel fBM + ridge heightmap
    let mut hmap: Vec<f32> = (0..res)
        .into_par_iter()
        .flat_map(|iy| {
            let v = iy as f32 / (res - 1) as f32;
            (0..res)
                .map(move |ix| {
                    let u = ix as f32 / (res - 1) as f32;
                    let base = fbm(u * 3.4, v * 3.4, seed, 5);
                    let ridge = 1.0 - (fbm(u * 5.8 + 11.3, v * 5.8 - 7.1, seed ^ 97, 3) * 2.0 - 1.0).abs();
                    let mut h = (base * 0.72 + ridge * 0.28).clamp(0.0, 1.0);
                    if spec.island_falloff {
                        let dx = (u - 0.5) * 2.0;
                        let dy = (v - 0.5) * 2.0;
                        let d = (dx * dx + dy * dy).sqrt();
                        let mask = (1.0 - ((d - 0.28) / 0.72).clamp(0.0, 1.0).powf(2.1)).max(0.0);
                        h *= mask;
                    }
                    h
                })
                .collect::<Vec<f32>>()
        })
        .collect();

    // 2. Hydraulic droplet erosion + gentle smoothing
    hydraulic_erode(&mut hmap, res, seed);

    // 3. Normalize height & sculpt flat spawn pad around origin (0, 0)
    let mut min_n = f32::INFINITY;
    let mut max_n = f32::NEG_INFINITY;
    for &v in &hmap {
        min_n = min_n.min(v);
        max_n = max_n.max(v);
    }
    let span = (max_n - min_n).max(1e-5);
    for v in &mut hmap {
        *v = (*v - min_n) / span;
    }

    let water_y = spec.water_level * spec.max_height_m;
    let pad_norm = (spec.water_level + 0.14).min(0.68);
    let pad_r = pad_frac.clamp(0.06, 0.45);
    let inner_r = pad_r * 1.05;
    let outer_r = pad_r * 2.2;
    for iy in 0..res {
        let ny = iy as f32 / (res - 1) as f32 - 0.5;
        for ix in 0..res {
            let nx = ix as f32 / (res - 1) as f32 - 0.5;
            let r = (nx * nx + ny * ny).sqrt() * 2.0;
            if r < outer_r {
                let w = if r <= inner_r {
                    1.0
                } else {
                    let t = ((r - inner_r) / (outer_r - inner_r)).clamp(0.0, 1.0);
                    1.0 - (t * t * (3.0 - 2.0 * t))
                };
                let idx = iy * res + ix;
                hmap[idx] = hmap[idx] * (1.0 - w) + pad_norm * w;
            }
        }
    }

    // 4. Build terrain mesh vertices (X, Y=m, Z) and smooth normals
    let nv = res * res;
    let mut pos = vec![0.0f32; nv * 3];
    let mut uv = vec![0.0f32; nv * 2];
    let step = size_m / (res - 1) as f32;
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];

    for iy in 0..res {
        let z = -half + iy as f32 * step;
        let v = iy as f32 / (res - 1) as f32;
        for ix in 0..res {
            let x = -half + ix as f32 * step;
            let u = ix as f32 / (res - 1) as f32;
            let y = hmap[iy * res + ix] * spec.max_height_m;
            let vi = iy * res + ix;
            pos[vi * 3] = x;
            pos[vi * 3 + 1] = y;
            pos[vi * 3 + 2] = z;
            uv[vi * 2] = u;
            uv[vi * 2 + 1] = v;
            for c in 0..3 {
                let val = pos[vi * 3 + c];
                min_p[c] = min_p[c].min(val);
                max_p[c] = max_p[c].max(val);
            }
        }
    }

    let normals: Vec<f32> = (0..nv)
        .into_par_iter()
        .flat_map(|vi| {
            let ix = vi % res;
            let iy = vi / res;
            let xl = hmap[iy * res + ix.saturating_sub(1)] * spec.max_height_m;
            let xr = hmap[iy * res + (ix + 1).min(res - 1)] * spec.max_height_m;
            let zd = hmap[iy.saturating_sub(1) * res + ix] * spec.max_height_m;
            let zu = hmap[(iy + 1).min(res - 1) * res + ix] * spec.max_height_m;
            let n = Vec3::new(xl - xr, 2.0 * step, zd - zu).normalize_or_zero();
            [n.x, n.y, n.z]
        })
        .collect();

    let mut indices = Vec::with_capacity((res - 1) * (res - 1) * 6);
    for iy in 0..(res - 1) {
        for ix in 0..(res - 1) {
            let a = (iy * res + ix) as u32;
            let b = (iy * res + ix + 1) as u32;
            let c = ((iy + 1) * res + ix) as u32;
            let d = ((iy + 1) * res + ix + 1) as u32;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    // 5. Bake biome albedo texture in parallel via rayon -> pure-Rust PNG
    let rgb: Vec<u8> = (0..tex_sz)
        .into_par_iter()
        .flat_map(|ty| {
            let fy = (ty as f32 / (tex_sz - 1) as f32) * (res - 1) as f32;
            (0..tex_sz)
                .flat_map(|tx| {
                    let fx = (tx as f32 / (tex_sz - 1) as f32) * (res - 1) as f32;
                    let (h, gx, gy) = sample_grid_bilinear(&hmap, res, fx, fy);
                    let slope = ((gx * res as f32).powi(2) + (gy * res as f32).powi(2)).sqrt();
                    let micro = fbm(tx as f32 * 0.08, ty as f32 * 0.08, seed ^ 313, 2) - 0.5;
                    let h_j = (h + micro * 0.05).clamp(0.0, 1.0);
                    let mut col = if h_j < spec.water_level + 0.04 {
                        spec.low_rgb
                    } else if h_j < 0.45 {
                        lerp_rgb(spec.low_rgb, spec.mid_rgb, (h_j - (spec.water_level + 0.04)) / 0.17)
                    } else if h_j < 0.76 {
                        lerp_rgb(spec.mid_rgb, spec.high_rgb, (h_j - 0.45) / 0.31)
                    } else {
                        lerp_rgb(spec.high_rgb, spec.peak_rgb, (h_j - 0.76) / 0.24)
                    };
                    let rock_w = ((slope - 1.1) / 1.4).clamp(0.0, 0.85);
                    if rock_w > 0.01 {
                        col = lerp_rgb(col, spec.rock_rgb, rock_w);
                    }
                    col
                })
                .collect::<Vec<u8>>()
        })
        .collect();
    let png_bytes = encode_rgb_png(tex_sz as u32, tex_sz as u32, &rgb);

    // 6. Water / Lava plane quad
    let w_pos: [f32; 12] = [
        -half, water_y, -half,
        half, water_y, -half,
        -half, water_y, half,
        half, water_y, half,
    ];
    let w_norm: [f32; 12] = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    let w_idx: [u32; 6] = [0, 2, 1, 1, 2, 3];

    // 6b. Procedural settlement buildings (cottages + watchtower) & multi-tier trees
    let mut prop_rng = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1357_2468);
    let mut buildings_accum = PropMeshAccum::new();
    let mut roofs_accum = PropMeshAccum::new();
    let mut trunks_accum = PropMeshAccum::new();
    let mut foliage_accum = PropMeshAccum::new();

    let mut placed_buildings: Vec<(f32, f32)> = Vec::new();
    let max_buildings = if spec.is_lava { 1 } else { 4 };
    let margin_b = (half - 4.5).max(4.0);
    for _ in 0..240 {
        if placed_buildings.len() >= max_buildings {
            break;
        }
        let wx = prop_rng.gen_range(-margin_b..margin_b);
        let wz = prop_rng.gen_range(-margin_b..margin_b);
        if (wx * wx + wz * wz).sqrt() < pad_r + 3.2 {
            continue;
        }
        if placed_buildings
            .iter()
            .any(|&(bx, bz)| (bx - wx).hypot(bz - wz) < 7.5)
        {
            continue;
        }
        let footprint_min = [
            sample_world_y(&hmap, res, size_m, spec.max_height_m, wx - 2.0, wz - 2.0),
            sample_world_y(&hmap, res, size_m, spec.max_height_m, wx + 2.0, wz - 2.0),
            sample_world_y(&hmap, res, size_m, spec.max_height_m, wx - 2.0, wz + 2.0),
            sample_world_y(&hmap, res, size_m, spec.max_height_m, wx + 2.0, wz + 2.0),
            sample_world_y(&hmap, res, size_m, spec.max_height_m, wx, wz),
        ]
        .into_iter()
        .fold(f32::INFINITY, f32::min);
        if footprint_min < water_y + 0.45 {
            continue;
        }
        let slope = sample_world_slope(&hmap, res, size_m, spec.max_height_m, wx, wz, step);
        if slope > 0.42 {
            continue;
        }
        let base_y = footprint_min - 0.28;
        let yaw = prop_rng.gen_range(0.0..std::f32::consts::TAU);
        if placed_buildings.is_empty() {
            // Watchtower anchor landmark
            let tower_h = 4.6;
            buildings_accum.append_box(Vec3::new(wx, base_y, wz), 1.55, tower_h, 1.55, yaw);
            buildings_accum.append_box(
                Vec3::new(wx, base_y + tower_h, wz),
                1.82,
                0.5,
                1.82,
                yaw,
            );
            roofs_accum.append_cone(Vec3::new(wx, base_y + tower_h + 0.5, wz), 2.35, 2.5, 8);
        } else {
            // Timber-trimmed stone cottage
            let hx = prop_rng.gen_range(1.65..2.2);
            let hz = prop_rng.gen_range(1.35..1.75);
            let wall_h = prop_rng.gen_range(2.3..2.85);
            buildings_accum.append_box(Vec3::new(wx, base_y, wz), hx, wall_h, hz, yaw);
            // Foundation plinth + front door lintel accent
            let door_off = glam::Mat3::from_rotation_y(yaw) * Vec3::new(0.0, 0.0, hz + 0.08);
            trunks_accum.append_box(
                Vec3::new(wx + door_off.x, base_y + 0.25, wz + door_off.z),
                0.42,
                1.45,
                0.12,
                yaw,
            );
            roofs_accum.append_gable_roof(
                Vec3::new(wx, base_y + wall_h, wz),
                hx + 0.25,
                1.45,
                hz + 0.24,
                yaw,
            );
        }
        placed_buildings.push((wx, wz));
    }

    let mut placed_trees: Vec<(f32, f32)> = Vec::new();
    let max_trees = match spec.name.as_str() {
        "desert" | "volcanic" => 10,
        _ => 28,
    };
    let margin_t = (half - 2.5).max(2.5);
    for _ in 0..420 {
        if placed_trees.len() >= max_trees {
            break;
        }
        let wx = prop_rng.gen_range(-margin_t..margin_t);
        let wz = prop_rng.gen_range(-margin_t..margin_t);
        if (wx * wx + wz * wz).sqrt() < pad_r + 2.4 {
            continue;
        }
        if placed_buildings
            .iter()
            .any(|&(bx, bz)| (bx - wx).hypot(bz - wz) < 3.8)
        {
            continue;
        }
        if placed_trees
            .iter()
            .any(|&(tx, tz)| (tx - wx).hypot(tz - wz) < 2.6)
        {
            continue;
        }
        let ground_y = sample_world_y(&hmap, res, size_m, spec.max_height_m, wx, wz);
        if ground_y < water_y + 0.3 {
            continue;
        }
        let slope = sample_world_slope(&hmap, res, size_m, spec.max_height_m, wx, wz, step);
        if slope > 0.72 {
            continue;
        }
        let scale = prop_rng.gen_range(0.82..1.32);
        let trunk_h = 1.65 * scale;
        let base_y = ground_y - 0.2;
        let yaw = prop_rng.gen_range(0.0..std::f32::consts::TAU);
        trunks_accum.append_box(
            Vec3::new(wx, base_y, wz),
            0.16 * scale,
            trunk_h,
            0.16 * scale,
            yaw,
        );
        // Three stacked conifer canopy cones
        foliage_accum.append_cone(
            Vec3::new(wx, base_y + trunk_h * 0.78, wz),
            1.28 * scale,
            1.85 * scale,
            7,
        );
        foliage_accum.append_cone(
            Vec3::new(wx, base_y + trunk_h * 0.78 + 0.95 * scale, wz),
            0.96 * scale,
            1.55 * scale,
            7,
        );
        foliage_accum.append_cone(
            Vec3::new(wx, base_y + trunk_h * 0.78 + 1.8 * scale, wz),
            0.62 * scale,
            1.2 * scale,
            7,
        );
        placed_trees.push((wx, wz));
    }

    // 7. Pack binary buffer + build valid glTF 2.0 JSON
    let mut bin = Vec::with_capacity(pos.len() * 4 * 3 + indices.len() * 4 + png_bytes.len() + 64_000);
    let (pos_off, pos_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&pos));
    let (norm_off, norm_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&normals));
    let (uv_off, uv_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&uv));
    let (idx_off, idx_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&indices));
    let (png_off, png_len) = push_padded_bytes(&mut bin, &png_bytes);
    let (wpos_off, wpos_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&w_pos));
    let (wnorm_off, wnorm_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&w_norm));
    let (widx_off, widx_len) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&w_idx));

    let water_base = [
        spec.water_rgb[0] as f32 / 255.0,
        spec.water_rgb[1] as f32 / 255.0,
        spec.water_rgb[2] as f32 / 255.0,
        if spec.is_lava { 0.96 } else { 0.72 },
    ];
    let water_node_name = if spec.is_lava { "Lava" } else { "Water" };
    let foliage_base = match spec.name.as_str() {
        "snow" => [0.16, 0.34, 0.28, 1.0],
        "desert" => [0.42, 0.52, 0.24, 1.0],
        "volcanic" => [0.22, 0.19, 0.18, 1.0],
        _ => [0.14, 0.42, 0.18, 1.0],
    };
    let roof_base = if spec.is_lava {
        [0.24, 0.22, 0.24, 1.0]
    } else if spec.name == "snow" {
        [0.34, 0.42, 0.52, 1.0]
    } else {
        [0.58, 0.25, 0.17, 1.0]
    };

    let mut nodes = vec![
        json!({ "name": "Terrain", "mesh": 0 }),
        json!({ "name": water_node_name, "mesh": 1 }),
    ];
    let mut meshes = vec![
        json!({
            "name": "Terrain",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "indices": 3,
                "material": 0
            }]
        }),
        json!({
            "name": water_node_name,
            "primitives": [{
                "attributes": { "POSITION": 4, "NORMAL": 5 },
                "indices": 6,
                "material": 1
            }]
        }),
    ];
    let mut materials = vec![
        json!({
            "name": "TerrainMat",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 },
                "metallicFactor": 0.02,
                "roughnessFactor": 0.88
            }
        }),
        json!({
            "name": water_node_name,
            "alphaMode": if spec.is_lava { "OPAQUE" } else { "BLEND" },
            "doubleSided": true,
            "pbrMetallicRoughness": {
                "baseColorFactor": water_base,
                "metallicFactor": 0.05,
                "roughnessFactor": if spec.is_lava { 0.35 } else { 0.12 }
            }
        }),
    ];
    let mut buffer_views = vec![
        json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }),
        json!({ "buffer": 0, "byteOffset": png_off, "byteLength": png_len }),
        json!({ "buffer": 0, "byteOffset": wpos_off, "byteLength": wpos_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": wnorm_off, "byteLength": wnorm_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": widx_off, "byteLength": widx_len, "target": 34963 }),
    ];
    let mut accessors = vec![
        json!({
            "bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3",
            "min": min_p, "max": max_p
        }),
        json!({ "bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3" }),
        json!({ "bufferView": 2, "componentType": 5126, "count": nv, "type": "VEC2" }),
        json!({ "bufferView": 3, "componentType": 5125, "count": indices.len(), "type": "SCALAR" }),
        json!({
            "bufferView": 5, "componentType": 5126, "count": 4, "type": "VEC3",
            "min": [-half, water_y, -half], "max": [half, water_y, half]
        }),
        json!({ "bufferView": 6, "componentType": 5126, "count": 4, "type": "VEC3" }),
        json!({ "bufferView": 7, "componentType": 5125, "count": 6, "type": "SCALAR" }),
    ];

    let mut total_tris = indices.len() / 3 + 2;
    let prop_groups: [(&str, &str, &PropMeshAccum, [f32; 4], f32); 4] = [
        ("Buildings", "BuildingStone", &buildings_accum, [0.54, 0.51, 0.47, 1.0], 0.90),
        ("Roofs", "RoofTile", &roofs_accum, roof_base, 0.78),
        ("TreeTrunks", "BarkMat", &trunks_accum, [0.34, 0.22, 0.13, 1.0], 0.92),
        ("Trees", "FoliageMat", &foliage_accum, foliage_base, 0.86),
    ];
    for (node_name, mat_name, accum, color, rough) in prop_groups {
        if accum.idx.is_empty() {
            continue;
        }
        let (po, pl) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.pos));
        let (no, nl) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.norm));
        let (io, il) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.idx));
        let bv_p = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": po, "byteLength": pl, "target": 34962 }));
        buffer_views.push(json!({ "buffer": 0, "byteOffset": no, "byteLength": nl, "target": 34962 }));
        buffer_views.push(json!({ "buffer": 0, "byteOffset": io, "byteLength": il, "target": 34963 }));
        let ac_p = accessors.len();
        let v_cnt = accum.pos.len() / 3;
        accessors.push(json!({
            "bufferView": bv_p, "componentType": 5126, "count": v_cnt, "type": "VEC3",
            "min": accum.min_p, "max": accum.max_p
        }));
        accessors.push(json!({ "bufferView": bv_p + 1, "componentType": 5126, "count": v_cnt, "type": "VEC3" }));
        accessors.push(json!({ "bufferView": bv_p + 2, "componentType": 5125, "count": accum.idx.len(), "type": "SCALAR" }));
        let mat_idx = materials.len();
        materials.push(json!({
            "name": mat_name,
            "pbrMetallicRoughness": {
                "baseColorFactor": color,
                "metallicFactor": 0.03,
                "roughnessFactor": rough
            }
        }));
        let mesh_idx = meshes.len();
        meshes.push(json!({
            "name": node_name,
            "primitives": [{
                "attributes": { "POSITION": ac_p, "NORMAL": ac_p + 1 },
                "indices": ac_p + 2,
                "material": mat_idx
            }]
        }));
        nodes.push(json!({ "name": node_name, "mesh": mesh_idx }));
        total_tris += accum.idx.len() / 3;
    }

    let scene_nodes: Vec<usize> = (0..nodes.len()).collect();
    let doc = json!({
        "asset": { "version": "2.0", "generator": "prometheus-rs/prom-3d" },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": [{ "sampler": 0, "source": 0 }],
        "samplers": [{ "magFilter": 9729, "minFilter": 9987 }],
        "images": [{ "bufferView": 4, "mimeType": "image/png" }],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{ "byteLength": bin.len() }]
    });

    write_glb(out_glb, &doc, &bin)?;

    let spawn_y = hmap[(res / 2) * res + (res / 2)] * spec.max_height_m;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let meta = json!({
        "biome": spec.name,
        "seed": seed,
        "size_m": size_m,
        "grid_res": res,
        "tex_size": tex_sz,
        "triangles": total_tris,
        "buildings": placed_buildings.len(),
        "trees": placed_trees.len(),
        "water_y": water_y,
        "spawn": [0.0, spawn_y, 0.0],
        "bounds_m": {
            "min_x": min_p[0], "max_x": max_p[0],
            "min_y": min_p[1], "max_y": max_p[1],
            "min_z": min_p[2], "max_z": max_p[2]
        },
        "elapsed_ms": elapsed_ms,
        "glb": out_glb.display().to_string()
    });
    let sidecar = out_glb.with_extension("world.json");
    let sidecar_tmp = std::path::PathBuf::from(format!("{}.tmp.{}", sidecar.display(), std::process::id()));
    std::fs::write(&sidecar_tmp, serde_json::to_string_pretty(&meta)?)?;
    if let Err(e) = std::fs::rename(&sidecar_tmp, &sidecar) {
        let _ = std::fs::remove_file(&sidecar_tmp);
        return Err(e.into());
    }
    Ok(meta)
}

/// Generate clean native procedural 3D GLB assets (`building`, `creature`, `setup-human`) scaled to meters (`1.70m` human height).
pub fn generate_preset_asset_glb(out_glb: &Path, preset: &str) -> Result<Value> {
    let kind = preset.trim().to_ascii_lowercase();
    let mut parts: Vec<(&str, [f32; 4], PropMeshAccum)> = Vec::new();
    match kind.as_str() {
        "building" | "house" => {
            let mut walls = PropMeshAccum::new();
            walls.append_box(Vec3::ZERO, 2.2, 3.2, 1.8, 0.0);
            walls.append_box(Vec3::new(1.8, 0.0, 0.0), 0.9, 2.2, 1.1, 0.0);
            let mut roof = PropMeshAccum::new();
            roof.append_gable_roof(Vec3::new(0.0, 3.2, 0.0), 2.35, 1.4, 1.95, 0.0);
            roof.append_gable_roof(Vec3::new(1.8, 2.2, 0.0), 1.0, 0.8, 1.2, 0.0);
            parts.push(("Walls", [0.68, 0.63, 0.56, 1.0], walls));
            parts.push(("Roof", [0.58, 0.24, 0.18, 1.0], roof));
        }
        "creature" | "quadruped" => {
            let mut body = PropMeshAccum::new();
            body.append_box(Vec3::new(0.0, 0.55, 0.0), 0.28, 0.42, 0.65, 0.0); // torso
            body.append_box(Vec3::new(0.0, 0.90, 0.68), 0.20, 0.30, 0.24, 0.0); // head
            for (lx, lz) in [(-0.18, 0.45), (0.18, 0.45), (-0.18, -0.45), (0.18, -0.45)] {
                body.append_box(Vec3::new(lx, 0.0, lz), 0.07, 0.55, 0.07, 0.0); // legs
            }
            body.append_box(Vec3::new(0.0, 0.72, -0.82), 0.05, 0.08, 0.35, 0.0); // tail
            parts.push(("CreatureBody", [0.46, 0.36, 0.28, 1.0], body));
        }
        "setup-human" | "human" | "hero" => {
            // Canonical 1.70m proportional humanoid reference rig blocks
            let mut torso = PropMeshAccum::new();
            torso.append_box(Vec3::new(0.0, 0.86, 0.0), 0.19, 0.52, 0.12, 0.0); // torso
            torso.append_box(Vec3::new(-0.27, 0.82, 0.0), 0.055, 0.54, 0.055, 0.0); // L arm
            torso.append_box(Vec3::new(0.27, 0.82, 0.0), 0.055, 0.54, 0.055, 0.0); // R arm
            torso.append_box(Vec3::new(-0.10, 0.0, 0.0), 0.07, 0.86, 0.08, 0.0); // L leg
            torso.append_box(Vec3::new(0.10, 0.0, 0.0), 0.07, 0.86, 0.08, 0.0); // R leg
            let mut head = PropMeshAccum::new();
            head.append_box(Vec3::new(0.0, 1.42, 0.0), 0.11, 0.28, 0.12, 0.0); // head top = 1.70m
            parts.push(("Body", [0.35, 0.52, 0.68, 1.0], torso));
            parts.push(("Head", [0.82, 0.68, 0.56, 1.0], head));
        }
        _ => bail!("unknown 3D asset preset '{preset}' (use building|creature|setup-human)"),
    }

    let mut bin = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut tris = 0usize;

    for (name, rgba, accum) in parts {
        let (po, pl) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.pos));
        let (no, nl) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.norm));
        let (io, il) = push_padded_bytes(&mut bin, bytemuck::cast_slice(&accum.idx));
        let bvp = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": po, "byteLength": pl, "target": 34962 }));
        buffer_views.push(json!({ "buffer": 0, "byteOffset": no, "byteLength": nl, "target": 34962 }));
        buffer_views.push(json!({ "buffer": 0, "byteOffset": io, "byteLength": il, "target": 34963 }));
        let acp = accessors.len();
        let vc = accum.pos.len() / 3;
        accessors.push(json!({ "bufferView": bvp, "componentType": 5126, "count": vc, "type": "VEC3", "min": accum.min_p, "max": accum.max_p }));
        accessors.push(json!({ "bufferView": bvp + 1, "componentType": 5126, "count": vc, "type": "VEC3" }));
        accessors.push(json!({ "bufferView": bvp + 2, "componentType": 5125, "count": accum.idx.len(), "type": "SCALAR" }));
        let mi = materials.len();
        materials.push(json!({ "name": name, "pbrMetallicRoughness": { "baseColorFactor": rgba, "metallicFactor": 0.05, "roughnessFactor": 0.8 } }));
        let msi = meshes.len();
        meshes.push(json!({ "name": name, "primitives": [{ "attributes": { "POSITION": acp, "NORMAL": acp + 1 }, "indices": acp + 2, "material": mi }] }));
        nodes.push(json!({ "name": name, "mesh": msi }));
        tris += accum.idx.len() / 3;
    }

    let doc = json!({
        "asset": { "version": "2.0", "generator": "prometheus-rs/prom-3d" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{ "byteLength": bin.len() }]
    });
    write_glb(out_glb, &doc, &bin)?;
    Ok(json!({ "preset": kind, "triangles": tris, "glb": out_glb.display().to_string() }))
}
