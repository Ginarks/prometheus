//! Shader registry, WGSL validator (`naga 27`), and built-in PBR + 8-mode post-process WGSL shaders.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderInfo {
    pub name: String,
    pub mode_id: u32,
    pub desc: String,
    pub custom: bool,
}

/// Return metadata for all 8 built-in post-process shaders.
pub fn builtin_shaders() -> Vec<ShaderInfo> {
    vec![
        ShaderInfo {
            name: "default".into(),
            mode_id: 0,
            desc: "Clean physically-based shading with ACES filmic tone mapping".into(),
            custom: false,
        },
        ShaderInfo {
            name: "echo".into(),
            mode_id: 1,
            desc: "Depth-buffer acoustic sonar rings and resonant silhouette contours".into(),
            custom: false,
        },
        ShaderInfo {
            name: "wave".into(),
            mode_id: 2,
            desc: "Depth-driven harmonic sound-vibration waves with chromatic dispersion".into(),
            custom: false,
        },
        ShaderInfo {
            name: "cel".into(),
            mode_id: 3,
            desc: "Sobel depth+luminance ink outlines with quantized cel-shading toon bands".into(),
            custom: false,
        },
        ShaderInfo {
            name: "pixel".into(),
            mode_id: 4,
            desc: "Retro pixelation with 4x4 Bayer ordered dithering and palette quantization".into(),
            custom: false,
        },
        ShaderInfo {
            name: "crt".into(),
            mode_id: 5,
            desc: "Curved CRT scanlines, phosphor aperture triad mask, and chromatic bleed".into(),
            custom: false,
        },
        ShaderInfo {
            name: "noir".into(),
            mode_id: 6,
            desc: "High-contrast monochrome film noir with silver-halide tone, grain, and vignette".into(),
            custom: false,
        },
        ShaderInfo {
            name: "cyber".into(),
            mode_id: 7,
            desc: "Cyberpunk neon depth-edge glow, holographic scan grid, and cyan/magenta split".into(),
            custom: false,
        },
    ]
}

/// Parse and semantically validate a WGSL shader source string using `naga 27`.
pub fn validate_wgsl(src: &str) -> Result<()> {
    if src.trim().is_empty() {
        bail!("WGSL shader source is empty");
    }
    let module = naga::front::wgsl::parse_str(src)
        .map_err(|e| anyhow::anyhow!("WGSL parse error:\n{}", e.emit_to_string(src)))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    validator.validate(&module).map_err(|e| {
        let err = naga::error::ShaderError {
            source: src.to_string(),
            label: Some("wgsl".to_string()),
            inner: Box::new(e),
        };
        anyhow::anyhow!("WGSL validation error:{err}")
    })?;
    Ok(())
}

/// Registry tracking the 8 built-in modes plus dynamically registered custom `.wgsl` post shaders.
#[derive(Debug, Clone)]
pub struct ShaderRegistry {
    builtins: Vec<ShaderInfo>,
    customs: BTreeMap<String, (ShaderInfo, String)>,
    next_custom_id: u32,
}

impl Default for ShaderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderRegistry {
    pub fn new() -> Self {
        Self {
            builtins: builtin_shaders(),
            customs: BTreeMap::new(),
            next_custom_id: 100,
        }
    }

    /// List all available shaders (built-ins followed by custom registered shaders).
    pub fn list(&self) -> Vec<ShaderInfo> {
        let mut out = self.builtins.clone();
        out.extend(self.customs.values().map(|(info, _)| info.clone()));
        out
    }

    /// Look up shader metadata by case-insensitive name.
    pub fn get(&self, name: &str) -> Option<ShaderInfo> {
        let key = name.trim().to_ascii_lowercase();
        if let Some(b) = self.builtins.iter().find(|s| s.name == key) {
            return Some(b.clone());
        }
        self.customs.get(&key).map(|(info, _)| info.clone())
    }

    /// Resolve a built-in shader name to its numeric `mode_id` (`0..=7`).
    pub fn resolve_mode(&self, name: &str) -> Option<u32> {
        let key = name.trim().to_ascii_lowercase();
        self.builtins
            .iter()
            .find(|s| s.name == key)
            .map(|s| s.mode_id)
    }

    /// Return custom WGSL source if `name` refers to a registered custom shader.
    pub fn custom_source(&self, name: &str) -> Option<&str> {
        let key = name.trim().to_ascii_lowercase();
        self.customs.get(&key).map(|(_, src)| src.as_str())
    }

    /// Validate and register a custom `.wgsl` post-process shader under `name`.
    ///
    /// Custom post-process shaders receive bind group 0:
    /// - `@group(0) @binding(0) var scene_tex: texture_2d<f32>;`
    /// - `@group(0) @binding(1) var scene_samp: sampler;`
    /// - `@group(0) @binding(2) var depth_tex: texture_depth_2d;`
    /// - `@group(0) @binding(3) var<uniform> post: PostUniforms;`
    pub fn register_custom_wgsl(
        &mut self,
        name: impl Into<String>,
        desc: impl Into<String>,
        wgsl_src: impl Into<String>,
    ) -> Result<ShaderInfo> {
        let key = name.into().trim().to_ascii_lowercase();
        if key.is_empty() || key.len() > 64 || key.chars().any(|c| c.is_control()) {
            bail!("custom shader name must be 1..=64 printable characters");
        }
        if self.builtins.iter().any(|b| b.name == key) {
            bail!("cannot override built-in shader '{key}'");
        }
        if !self.customs.contains_key(&key) && self.customs.len() >= 64 {
            bail!("custom shader registry limit reached (64)");
        }
        let src = wgsl_src.into();
        if src.len() > 128 * 1024 {
            bail!("custom WGSL source exceeds 128 KiB limit");
        }
        validate_wgsl(&src)?;

        let mode_id = if let Some((existing, _)) = self.customs.get(&key) {
            existing.mode_id
        } else {
            let id = self.next_custom_id;
            self.next_custom_id += 1;
            id
        };
        let desc_str = desc.into();
        let info = ShaderInfo {
            name: key.clone(),
            mode_id,
            desc: if desc_str.is_empty() {
                format!("Custom WGSL post-process shader '{key}'")
            } else {
                desc_str
            },
            custom: true,
        };
        self.customs.insert(key, (info.clone(), src));
        Ok(info)
    }

    /// Load, validate, and register a custom `.wgsl` shader file (named after its file stem).
    pub fn load_custom_file(&mut self, path: &Path) -> Result<ShaderInfo> {
        let src = std::fs::read_to_string(path)
            .with_context(|| format!("reading custom WGSL shader {}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow::anyhow!("invalid custom shader filename {}", path.display()))?;
        self.register_custom_wgsl(
            name,
            format!("Custom WGSL shader from {}", path.display()),
            src,
        )
    }

    /// Load all `*.wgsl` files from a directory into the registry.
    pub fn load_custom_dir(&mut self, dir: &Path) -> Result<Vec<ShaderInfo>> {
        let mut loaded = Vec::new();
        if !dir.is_dir() {
            return Ok(loaded);
        }
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| format!("reading shader directory {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("wgsl"))
            })
            .collect();
        paths.sort();
        for p in paths {
            loaded.push(self.load_custom_file(&p)?);
        }
        Ok(loaded)
    }
}

/// Pass 1: 3D PBR scene shader (Lambert + hemisphere ambient + Blinn-GGX specular + Fresnel rim + ACES tonemap).
pub const SCENE_WGSL: &str = r#"
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sky_color: vec4<f32>,
    ground_color: vec4<f32>,
};

struct DrawUniforms {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>, // x = metallic, y = roughness, z = has_texture, w = alpha_cutoff
    skin_params: vec4<f32>, // x = skin_base_idx (< 0.0 => unskinned)
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<storage, read> skin_mats: array<mat4x4<f32>>;

@group(1) @binding(0) var<uniform> draw_u: DrawUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var albedo_samp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(inp: VsIn) -> VsOut {
    var out: VsOut;
    var wp: vec4<f32>;
    var wn: vec3<f32>;
    let wsum = inp.weights.x + inp.weights.y + inp.weights.z + inp.weights.w;
    if (draw_u.skin_params.x >= 0.0 && wsum > 0.0001) {
        let base_j = u32(draw_u.skin_params.x);
        let inv_w = 1.0 / wsum;
        let m = skin_mats[base_j + inp.joints.x] * (inp.weights.x * inv_w)
              + skin_mats[base_j + inp.joints.y] * (inp.weights.y * inv_w)
              + skin_mats[base_j + inp.joints.z] * (inp.weights.z * inv_w)
              + skin_mats[base_j + inp.joints.w] * (inp.weights.w * inv_w);
        wp = m * vec4<f32>(inp.pos, 1.0);
        wn = (m * vec4<f32>(inp.normal, 0.0)).xyz;
    } else {
        wp = draw_u.model * vec4<f32>(inp.pos, 1.0);
        wn = (draw_u.normal_mat * vec4<f32>(inp.normal, 0.0)).xyz;
    }
    out.clip_pos = scene.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.uv = inp.uv;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(inp: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tex_sample = textureSample(albedo_tex, albedo_samp, inp.uv);
    let albedo = tex_sample * draw_u.base_color;
    let alpha_cutoff = draw_u.pbr_params.w;
    if (alpha_cutoff > 0.0 && albedo.a < alpha_cutoff) {
        discard;
    }

    var n = normalize(inp.world_normal + vec3<f32>(0.0, 1e-5, 0.0));
    if (!is_front) {
        n = -n;
    }

    let v = normalize(scene.camera_pos.xyz - inp.world_pos);
    let l_sun = normalize(scene.sun_dir.xyz);
    let l_fill = normalize(vec3<f32>(-l_sun.x * 0.8, 0.35, -l_sun.z * 0.8));

    let metallic = clamp(draw_u.pbr_params.x, 0.0, 1.0);
    let roughness = clamp(draw_u.pbr_params.y, 0.06, 1.0);

    // Key sun Lambert + microfacet-weighted Blinn-Phong specular
    let n_dot_l = max(dot(n, l_sun), 0.0);
    let h_vec = normalize(l_sun + v);
    let n_dot_h = max(dot(n, h_vec), 0.0);
    let n_dot_v = max(dot(n, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo.rgb, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(h_vec, v), 0.0), 5.0);
    let shininess = mix(128.0, 6.0, roughness * roughness);
    let spec_norm = (shininess + 8.0) / 25.13274;
    let spec = fresnel * pow(n_dot_h, shininess) * spec_norm * (1.0 - roughness * 0.65) * n_dot_l;

    let diffuse_albedo = albedo.rgb * (1.0 - metallic * 0.85);
    let sun_radiance = vec3<f32>(1.05, 0.99, 0.90) * 1.45;
    let direct_key = (diffuse_albedo * n_dot_l + spec) * sun_radiance;

    // Soft cool fill light from opposite azimuth
    let fill_ndl = max(dot(n, l_fill), 0.0);
    let direct_fill = diffuse_albedo * fill_ndl * (scene.sky_color.rgb * 0.45 + vec3<f32>(0.08));

    // Hemisphere ambient (sky top + warm ground bounce)
    let hemi_t = n.y * 0.5 + 0.5;
    let hemi_amb = mix(scene.ground_color.rgb, scene.sky_color.rgb * 1.15 + vec3<f32>(0.08), hemi_t) * diffuse_albedo * 0.55;

    // Silhouette Fresnel rim light
    let rim = pow(1.0 - n_dot_v, 3.2) * (scene.sky_color.rgb * 0.5 + vec3<f32>(0.18)) * (0.28 + 0.22 * n.y);

    var lit = direct_key + direct_fill + hemi_amb + rim;

    // Gentle aerial perspective fog at far range
    let cam_dist = length(scene.camera_pos.xyz - inp.world_pos);
    let fog_factor = clamp((cam_dist - 120.0) / 600.0, 0.0, 0.42);
    lit = mix(lit, scene.sky_color.rgb, fog_factor);

    let mapped = aces_tonemap(lit);
    return vec4<f32>(mapped, albedo.a);
}
"#;

/// Standalone fullscreen triangle vertex shader used for fragment-only custom post-process shaders.
pub const POST_VS_WGSL: &str = r#"
struct PostVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> PostVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: PostVsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}
"#;

/// Pass 2: Fullscreen post-process shader implementing all 8 built-in modes (`0..=7`).
pub const POST_WGSL: &str = r#"
struct PostUniforms {
    resolution: vec4<f32>, // x = width, y = height, z = 1/width, w = 1/height
    params: vec4<f32>,     // x = time_s, y = audio_level, z = intensity, w = aspect
    cam_planes: vec4<f32>, // x = near, y = far, z = scene_radius, w = 0
    flags: vec4<u32>,      // x = mode_id
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var<uniform> post: PostUniforms;

struct PostVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> PostVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: PostVsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

var<private> BAYER4: array<f32, 16> = array<f32, 16>(
     0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
    12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
     3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
    15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0,
);

fn load_depth_uv(uv: vec2<f32>) -> f32 {
    let max_xy = vec2<i32>(i32(post.resolution.x) - 1, i32(post.resolution.y) - 1);
    let coord = clamp(vec2<i32>(uv * post.resolution.xy), vec2<i32>(0, 0), max_xy);
    return textureLoad(depth_tex, coord, 0);
}

fn linearize_depth(d: f32) -> f32 {
    let n = post.cam_planes.x;
    let f = post.cam_planes.y;
    return (n * f) / max(f - d * (f - n), 1e-4);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn hash12(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let p3b = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3b.x + p3b.y) * p3b.z);
}

fn depth_sobel(uv: vec2<f32>) -> f32 {
    let tx = post.resolution.z;
    let ty = post.resolution.w;
    let scale = max(post.cam_planes.z, 1.0);
    let d00 = linearize_depth(load_depth_uv(uv + vec2<f32>(-tx, -ty))) / scale;
    let d10 = linearize_depth(load_depth_uv(uv + vec2<f32>(0.0, -ty))) / scale;
    let d20 = linearize_depth(load_depth_uv(uv + vec2<f32>( tx, -ty))) / scale;
    let d01 = linearize_depth(load_depth_uv(uv + vec2<f32>(-tx, 0.0))) / scale;
    let d21 = linearize_depth(load_depth_uv(uv + vec2<f32>( tx, 0.0))) / scale;
    let d02 = linearize_depth(load_depth_uv(uv + vec2<f32>(-tx,  ty))) / scale;
    let d12 = linearize_depth(load_depth_uv(uv + vec2<f32>(0.0,  ty))) / scale;
    let d22 = linearize_depth(load_depth_uv(uv + vec2<f32>( tx,  ty))) / scale;

    let gx = -d00 - 2.0 * d01 - d02 + d20 + 2.0 * d21 + d22;
    let gy = -d00 - 2.0 * d10 - d20 + d02 + 2.0 * d12 + d22;
    return sqrt(gx * gx + gy * gy);
}

@fragment
fn fs_main(inp: PostVsOut) -> @location(0) vec4<f32> {
    let uv = inp.uv;
    let mode = post.flags.x;
    let time_s = post.params.x;
    let audio = clamp(post.params.y, 0.0, 2.0);
    let intensity = clamp(post.params.z, 0.0, 2.0);
    let tx = post.resolution.z;
    let ty = post.resolution.w;

    let base_lin = textureSample(scene_tex, scene_samp, uv).rgb;
    let raw_d = load_depth_uv(uv);
    let z_lin = linearize_depth(raw_d);
    let is_geom = select(0.0, 1.0, raw_d < 0.9995);
    let scale = max(post.cam_planes.z, 1.0);

    // Mode 0: default clean PBR passthrough
    if (mode == 0u) {
        return vec4<f32>(base_lin, 1.0);
    }

    // Mode 1: echo — depth-buffer sound-vibration sonar rings & silhouette resonance
    if (mode == 1u) {
        let norm_z = z_lin / scale;
        let pulse_freq = 14.0 + audio * 8.0;
        let phase = norm_z * pulse_freq - time_s * (3.8 + audio * 2.5);
        let ring_primary = pow(0.5 + 0.5 * sin(phase * 3.14159), 6.0);
        let ring_harmonic = pow(0.5 + 0.5 * sin(phase * 6.28318 + 0.8), 10.0) * (0.45 + 0.55 * audio);
        let sweep_center = fract(time_s * 0.28 + 0.15) * 3.2;
        let sweep_band = exp(-pow((norm_z - sweep_center) * 5.0, 2.0)) * (0.75 + 0.65 * audio);
        let d_edge = clamp(depth_sobel(uv) * 2.8, 0.0, 1.0);

        let dark_world = base_lin * vec3<f32>(0.22, 0.30, 0.42);
        let cyan_glow = vec3<f32>(0.06, 0.88, 1.00) * (ring_primary * 0.85 + d_edge * 0.95);
        let gold_ping = vec3<f32>(0.25, 1.00, 0.72) * (ring_harmonic * 0.65 + sweep_band * 1.15);
        let echo_col = dark_world + (cyan_glow + gold_ping) * is_geom;
        let sky_tint = base_lin * vec3<f32>(0.18, 0.26, 0.40);
        let final_echo = mix(sky_tint, echo_col, is_geom);
        return vec4<f32>(mix(base_lin, final_echo, clamp(intensity, 0.0, 1.0)), 1.0);
    }

    // Mode 2: wave — depth-driven sound-vibration ripple distortion + chromatic wave crests
    if (mode == 2u) {
        let norm_z = z_lin / scale;
        let amp = (0.0045 + 0.0065 * audio) * intensity * (0.35 + 0.65 * is_geom);
        let wave_phase = norm_z * 16.0 - time_s * 4.5 + uv.y * 12.0;
        let dx = sin(wave_phase) * amp;
        let dy = cos(norm_z * 12.0 - time_s * 3.6 + uv.x * 10.0) * amp * 0.85;
        let w_uv = clamp(uv + vec2<f32>(dx, dy), vec2<f32>(0.001), vec2<f32>(0.999));
        let ca = amp * 1.35;
        let cr = textureSample(scene_tex, scene_samp, clamp(w_uv + vec2<f32>(ca, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).r;
        let cg = textureSample(scene_tex, scene_samp, w_uv).g;
        let cb = textureSample(scene_tex, scene_samp, clamp(w_uv - vec2<f32>(ca, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).b;
        let crest = pow(0.5 + 0.5 * sin(wave_phase * 2.0), 8.0) * is_geom * (0.20 + 0.35 * audio) * intensity;
        let wave_col = vec3<f32>(cr, cg, cb) + vec3<f32>(0.10, 0.55, 0.95) * crest;
        return vec4<f32>(wave_col, 1.0);
    }

    // Mode 3: cel — Sobel depth+color ink outlines + quantized cel toon bands
    if (mode == 3u) {
        let c00 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>(-tx, -ty)).rgb));
        let c10 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>(0.0, -ty)).rgb));
        let c20 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>( tx, -ty)).rgb));
        let c01 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>(-tx, 0.0)).rgb));
        let c21 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>( tx, 0.0)).rgb));
        let c02 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>(-tx,  ty)).rgb));
        let c12 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>(0.0,  ty)).rgb));
        let c22 = luma(linear_to_srgb(textureSample(scene_tex, scene_samp, uv + vec2<f32>( tx,  ty)).rgb));

        let gx = -c00 - 2.0 * c01 - c02 + c20 + 2.0 * c21 + c22;
        let gy = -c00 - 2.0 * c10 - c20 + c02 + 2.0 * c12 + c22;
        let col_edge = sqrt(gx * gx + gy * gy);
        let d_edge = depth_sobel(uv) * 2.2;
        let edge = smoothstep(0.22, 0.58, max(col_edge * 1.15, d_edge));

        let srgb = linear_to_srgb(base_lin);
        let lum = max(luma(srgb), 1e-4);
        let bands = 4.0;
        let q_lum = (floor(lum * bands + 0.35) + 0.25) / bands;
        let sat_col = mix(vec3<f32>(lum), srgb, 1.22);
        let toon_srgb = clamp(sat_col * (q_lum / lum), vec3<f32>(0.0), vec3<f32>(1.0));
        let inked = mix(toon_srgb, vec3<f32>(0.04, 0.03, 0.05), edge * clamp(intensity, 0.0, 1.0));
        return vec4<f32>(mix(base_lin, srgb_to_linear(inked), clamp(intensity, 0.0, 1.0)), 1.0);
    }

    // Mode 4: pixel — retro pixelation + 4x4 Bayer ordered dithering + color quantization
    if (mode == 4u) {
        let block = max(2.0, floor(4.0 * max(intensity, 0.5)));
        let cell = floor((uv * post.resolution.xy) / block);
        let snap_uv = clamp((cell + vec2<f32>(0.5)) * block * post.resolution.zw, vec2<f32>(0.001), vec2<f32>(0.999));
        let pix_srgb = linear_to_srgb(textureSample(scene_tex, scene_samp, snap_uv).rgb);

        let bx = u32(cell.x) & 3u;
        let by = u32(cell.y) & 3u;
        let threshold = BAYER4[by * 4u + bx] - 0.5;
        let levels = 6.0;
        let dithered = clamp(floor((pix_srgb + vec3<f32>(threshold / levels)) * levels + 0.5) / levels, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(srgb_to_linear(dithered), 1.0);
    }

    // Mode 5: crt — barrel curvature, RGB phosphor triad, scanlines, chromatic aberration
    if (mode == 5u) {
        let centered = uv * 2.0 - vec2<f32>(1.0);
        let r2 = dot(centered, centered);
        let k = 0.14 * intensity;
        let curved = centered * (1.0 + k * r2);
        let c_uv = curved * 0.5 + vec2<f32>(0.5);
        let in_bounds = step(0.0, c_uv.x) * step(c_uv.x, 1.0) * step(0.0, c_uv.y) * step(c_uv.y, 1.0);

        let ca = 0.0028 * intensity;
        let uv_c = clamp(c_uv, vec2<f32>(0.001), vec2<f32>(0.999));
        let r = textureSample(scene_tex, scene_samp, clamp(uv_c + vec2<f32>(ca, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).r;
        let g = textureSample(scene_tex, scene_samp, uv_c).g;
        let b = textureSample(scene_tex, scene_samp, clamp(uv_c - vec2<f32>(ca, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).b;
        var col = vec3<f32>(r, g, b);

        let scan = 0.78 + 0.22 * sin(c_uv.y * post.resolution.y * 3.14159);
        let triad_x = u32(floor(c_uv.x * post.resolution.x)) % 3u;
        var mask = vec3<f32>(0.90, 0.90, 0.90);
        if (triad_x == 0u) {
            mask = vec3<f32>(1.12, 0.88, 0.88);
        } else if (triad_x == 1u) {
            mask = vec3<f32>(0.88, 1.12, 0.88);
        } else {
            mask = vec3<f32>(0.88, 0.88, 1.12);
        }
        let vig = clamp(1.0 - r2 * 0.32, 0.25, 1.0);
        col = col * scan * mask * vig * in_bounds;
        return vec4<f32>(col, 1.0);
    }

    // Mode 6: noir — high-contrast monochrome film noir with silver tint, grain & vignette
    if (mode == 6u) {
        let srgb = linear_to_srgb(base_lin);
        let y = luma(srgb);
        // S-curve contrast crush
        let contrasted = smoothstep(0.06, 0.94, pow(y, 1.12));
        let grain = (hash12(inp.clip_pos.xy + vec2<f32>(time_s * 60.0, time_s * 37.0)) - 0.5) * 0.07 * intensity;
        let centered = uv * 2.0 - vec2<f32>(1.0);
        let vig = clamp(1.0 - dot(centered, centered) * 0.48, 0.18, 1.0);
        let mono = clamp(contrasted * vig + grain, 0.0, 1.0);
        let silver = vec3<f32>(mono * 1.02, mono * 0.99, mono * 0.94);
        return vec4<f32>(mix(base_lin, srgb_to_linear(silver), clamp(intensity, 0.0, 1.0)), 1.0);
    }

    // Mode 7: cyber — neon depth-edge glow, holographic scan grid & cyan/magenta chromatic split
    let ca_x = (0.004 + 0.003 * audio) * intensity;
    let r_c = textureSample(scene_tex, scene_samp, clamp(uv + vec2<f32>(ca_x, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).r;
    let g_c = base_lin.g;
    let b_c = textureSample(scene_tex, scene_samp, clamp(uv - vec2<f32>(ca_x, 0.0), vec2<f32>(0.001), vec2<f32>(0.999))).b;

    let d_edge = clamp(depth_sobel(uv) * 3.0, 0.0, 1.0);
    let norm_z = z_lin / scale;
    let holo_grid = pow(0.5 + 0.5 * sin(norm_z * 26.0 - time_s * 5.0), 12.0) * is_geom;
    let h_scan = 0.88 + 0.12 * sin(uv.y * post.resolution.y * 1.5 + time_s * 8.0);

    let graded = vec3<f32>(r_c * 1.08, g_c * 0.72, b_c * 1.32) * 0.62 + vec3<f32>(0.02, 0.01, 0.06);
    let neon = vec3<f32>(0.04, 0.95, 1.00) * (d_edge * 1.15)
             + vec3<f32>(1.00, 0.10, 0.76) * (holo_grid * (0.65 + 0.45 * audio));
    let cyber_col = (graded + neon * intensity) * h_scan;
    return vec4<f32>(mix(base_lin, cyber_col, clamp(intensity, 0.0, 1.0)), 1.0);
}
"#;
