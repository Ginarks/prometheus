//! Headless `wgpu 27` Vulkan/GLES 3D GLB renderer + 2-pass programmable post-process pipeline.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use glam::{Mat4, Vec3, Vec4};
use prom_3d::glb::{GlbDoc, read_accessor_f32, read_accessor_u32};
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::pose::{
    AnimClip, Skin, compute_skin_matrices, evaluate_pose_with_clip, load_clips, load_skins,
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;
use wgpu::util::DeviceExt;

use crate::png_dec::decode_png;
use crate::shaders::{POST_VS_WGSL, POST_WGSL, SCENE_WGSL, ShaderInfo, ShaderRegistry};

#[derive(Debug, Clone)]
pub struct Camera {
    pub eye: glam::Vec3,
    pub target: glam::Vec3,
    pub fovy_deg: f32,
    pub near: f32,
    pub far: f32,
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub shader: String,
    pub time_s: f32,
    pub audio_level: f32,
    pub intensity: f32,
    pub sky_rgb: [f32; 3],
    pub camera: Option<Camera>,
    pub clip_idx: usize,
    pub clip_time_s: f32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            shader: "default".to_string(),
            time_s: 0.0,
            audio_level: 0.5,
            intensity: 1.0,
            sky_rgb: [0.16, 0.28, 0.45],
            camera: None,
            clip_idx: 0,
            clip_time_s: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RenderResult {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub elapsed_ms: f64,
    pub backend: String,
    pub adapter_name: String,
    pub shader: String,
}

const MAX_SKIN_MATS: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    joints: [u32; 4],
    weights: [f32; 4],
}

// SAFETY: Vertex is #[repr(C)] containing only tightly-packed f32/u32 arrays with no padding.
unsafe impl bytemuck::Zeroable for Vertex {}
unsafe impl bytemuck::Pod for Vertex {}

impl Vertex {
    const ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Uint32x4,
        4 => Float32x4,
    ];

    fn layout<'a>() -> wgpu::VertexBufferLayout<'a> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
}

// SAFETY: SceneUniforms is #[repr(C)] containing only f32 arrays with no padding.
unsafe impl bytemuck::Zeroable for SceneUniforms {}
unsafe impl bytemuck::Pod for SceneUniforms {}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrawUniforms {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    pbr_params: [f32; 4],
    skin_params: [f32; 4],
}

// SAFETY: DrawUniforms is #[repr(C)] containing only f32 arrays with no padding.
unsafe impl bytemuck::Zeroable for DrawUniforms {}
unsafe impl bytemuck::Pod for DrawUniforms {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostUniforms {
    resolution: [f32; 4],
    params: [f32; 4],
    cam_planes: [f32; 4],
    flags: [u32; 4],
}

// SAFETY: PostUniforms is #[repr(C)] containing only f32/u32 arrays with no padding.
unsafe impl bytemuck::Zeroable for PostUniforms {}
unsafe impl bytemuck::Pod for PostUniforms {}

struct GpuDraw {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    index_format: wgpu::IndexFormat,
    bind_group: wgpu::BindGroup,
    is_blend: bool,
    double_sided: bool,
    is_skinned: bool,
    sphere_center: Vec3,
    sphere_radius: f32,
}

struct RenderTargetCache {
    width: u32,
    height: u32,
    padded_bpr: u32,
    _scene_color: wgpu::Texture,
    scene_color_view: wgpu::TextureView,
    _scene_depth: wgpu::Texture,
    scene_depth_view: wgpu::TextureView,
    post_color: wgpu::Texture,
    post_color_view: wgpu::TextureView,
    scene_ubuf: wgpu::Buffer,
    skin_sbuf: wgpu::Buffer,
    post_ubuf: wgpu::Buffer,
    scene_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    staging: wgpu::Buffer,
}

pub struct UploadedScene {
    draws: Vec<GpuDraw>,
    bmin: Vec3,
    bmax: Vec3,
    clips: Vec<AnimClip>,
    skins: Vec<Skin>,
    skin_offsets: Vec<usize>,
    pose_doc: GlbDoc,
}

impl UploadedScene {
    /// Return world-space axis-aligned bounding box `(min, max)` computed during GPU upload.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.bmin, self.bmax)
    }

    /// Return skeletal animation clips extracted from the uploaded GLB.
    pub fn clips(&self) -> &[AnimClip] {
        &self.clips
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn auto_camera(
    bmin: Vec3,
    bmax: Vec3,
    width: u32,
    height: u32,
    azimuth_deg: f32,
    elevation_deg: f32,
) -> Camera {
    let (center, extent) = if bmin.x <= bmax.x && bmin.is_finite() && bmax.is_finite() {
        ((bmin + bmax) * 0.5, (bmax - bmin).max(Vec3::splat(0.1)))
    } else {
        (Vec3::ZERO, Vec3::splat(2.0))
    };
    let radius = (extent.length() * 0.5).max(0.5);
    let fovy_deg = 42.0f32;
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let half_fovy = (fovy_deg.to_radians() * 0.5).tan();
    let half_fovx = half_fovy * aspect;

    let dist_sphere = (radius / half_fovy.min(half_fovx)) * 0.82;
    let dist_y = (extent.y * 0.65) / half_fovy;
    let dist = dist_sphere.max(dist_y).max(0.5);

    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos());
    let eye = center + dir * dist;

    let near = (dist * 0.01).clamp(0.02, 1.0);
    let far = (dist + radius * 4.5).max(near + 100.0);
    Camera {
        eye,
        target: center,
        fovy_deg,
        near,
        far,
    }
}

fn compute_vertex_normals(pos: &[f32], indices: &[u32]) -> Vec<f32> {
    let nv = pos.len() / 3;
    let mut accum = vec![Vec3::ZERO; nv];
    for &tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let p0 = Vec3::new(pos[i0 * 3], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
        let p1 = Vec3::new(pos[i1 * 3], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
        let p2 = Vec3::new(pos[i2 * 3], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);
        let n = (p1 - p0).cross(p2 - p0);
        accum[i0] += n;
        accum[i1] += n;
        accum[i2] += n;
    }
    let mut out = Vec::with_capacity(nv * 3);
    for n in accum {
        let u = if n.length_squared() > 1e-12 {
            n.normalize()
        } else {
            Vec3::Y
        };
        out.extend_from_slice(&[u.x, u.y, u.z]);
    }
    out
}

fn request_adapter(backends: wgpu::Backends, force_fallback: bool) -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    if force_fallback {
        futures::executor::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .ok()
    } else {
        for pref in [
            wgpu::PowerPreference::HighPerformance,
            wgpu::PowerPreference::LowPower,
        ] {
            if let Ok(adapter) =
                futures::executor::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: pref,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
            {
                return Some(adapter);
            }
        }
        None
    }
}

pub struct HeadlessRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    backend_name: String,
    adapter_name: String,
    scene_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    scene_pipeline_opaque: wgpu::RenderPipeline,
    scene_pipeline_opaque_ds: wgpu::RenderPipeline,
    scene_pipeline_blend: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
    post_pipeline_layout: wgpu::PipelineLayout,
    post_vs_module: wgpu::ShaderModule,
    post_builtin_pipeline: wgpu::RenderPipeline,
    custom_post_pipelines: HashMap<String, wgpu::RenderPipeline>,
    linear_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    white_tex_view: wgpu::TextureView,
    registry: ShaderRegistry,
    target_cache: Option<RenderTargetCache>,
}

impl HeadlessRenderer {
    /// Initialize a headless `wgpu 27` device & pipelines (prefers Vulkan hardware, falls back cleanly).
    pub fn new() -> Result<Self> {
        let adapter = request_adapter(wgpu::Backends::VULKAN, false)
            .or_else(|| request_adapter(wgpu::Backends::PRIMARY, false))
            .or_else(|| request_adapter(wgpu::Backends::GL, false))
            .or_else(|| request_adapter(wgpu::Backends::VULKAN, true))
            .or_else(|| request_adapter(wgpu::Backends::GL, true))
            .or_else(|| request_adapter(wgpu::Backends::all(), true))
            .ok_or_else(|| {
                anyhow::anyhow!("no suitable wgpu Vulkan/GL GPU or software fallback adapter found")
            })?;

        let info = adapter.get_info();
        let backend_name = format!("{:?}", info.backend);
        let adapter_name = info.name.clone();

        let (device, queue) = futures::executor::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("prom-render-device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
        ))
        .map_err(|e| anyhow::anyhow!("failed to request wgpu device on {adapter_name}: {e}"))?;

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene-pipeline-layout"),
            bind_group_layouts: &[&scene_bgl, &draw_bgl],
            push_constant_ranges: &[],
        });

        let scene_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
        });

        let make_scene_pipeline =
            |label: &str, blend: Option<wgpu::BlendState>, cull_mode: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&scene_layout),
                    vertex: wgpu::VertexState {
                        module: &scene_module,
                        entry_point: Some("vs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Vertex::layout()],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &scene_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            })
        };

        let scene_pipeline_opaque =
            make_scene_pipeline("scene-pipeline-opaque", None, Some(wgpu::Face::Back));
        let scene_pipeline_opaque_ds =
            make_scene_pipeline("scene-pipeline-opaque-ds", None, None);
        let scene_pipeline_blend = make_scene_pipeline(
            "scene-pipeline-blend",
            Some(wgpu::BlendState::ALPHA_BLENDING),
            None,
        );

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-pipeline-layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let post_vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-vs-wgsl"),
            source: wgpu::ShaderSource::Wgsl(POST_VS_WGSL.into()),
        });

        let post_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-wgsl"),
            source: wgpu::ShaderSource::Wgsl(POST_WGSL.into()),
        });

        let post_builtin_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("post-builtin-pipeline"),
                layout: Some(&post_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &post_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &post_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("albedo-linear-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post-clamp-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let white_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("white-fallback-tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &white_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let white_tex_view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            device,
            queue,
            backend_name,
            adapter_name,
            scene_bgl,
            draw_bgl,
            scene_pipeline_opaque,
            scene_pipeline_opaque_ds,
            scene_pipeline_blend,
            post_bgl,
            post_pipeline_layout,
            post_vs_module,
            post_builtin_pipeline,
            custom_post_pipelines: HashMap::new(),
            linear_sampler,
            clamp_sampler,
            white_tex_view,
            registry: ShaderRegistry::new(),
            target_cache: None,
        })
    }

    /// Return `(backend_name, adapter_name)` for the active GPU/software adapter.
    pub fn backend_info(&self) -> (&str, &str) {
        (&self.backend_name, &self.adapter_name)
    }

    /// Borrow the shader registry (built-ins + custom WGSL shaders).
    pub fn shader_registry(&self) -> &ShaderRegistry {
        &self.registry
    }

    /// Mutably borrow the shader registry.
    pub fn shader_registry_mut(&mut self) -> &mut ShaderRegistry {
        &mut self.registry
    }

    /// Register a custom `.wgsl` post-process shader and invalidate any cached pipeline for that name.
    pub fn register_custom_shader(
        &mut self,
        name: impl Into<String>,
        desc: impl Into<String>,
        wgsl_src: impl Into<String>,
    ) -> Result<ShaderInfo> {
        let info = self.registry.register_custom_wgsl(name, desc, wgsl_src)?;
        self.custom_post_pipelines.remove(&info.name);
        Ok(info)
    }

    pub fn upload_glb(&self, glb: &GlbDoc) -> Result<UploadedScene> {
        let meshes = glb
            .doc
            .get("meshes")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let materials = glb
            .doc
            .get("materials")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let textures = glb
            .doc
            .get("textures")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let nodes = glb
            .doc
            .get("nodes")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);

        let world_mats = evaluate_pose_with_clip(glb, None, 0.0);
        let clips = load_clips(glb);
        let skins = load_skins(glb);
        let mut skin_offsets = Vec::with_capacity(skins.len());
        let mut acc_off = 0usize;
        for sk in &skins {
            skin_offsets.push(acc_off);
            acc_off += sk.joints.len();
        }
        let pose_doc = GlbDoc {
            doc: serde_json::json!({
                "nodes": glb.doc.get("nodes").cloned().unwrap_or_else(|| Value::Array(Vec::new()))
            }),
            bin: Vec::new(),
        };

        let mut mesh_instances: Vec<(usize, Mat4, Option<usize>)> = Vec::new();
        if !nodes.is_empty() {
            for (ni, node) in nodes.iter().enumerate() {
                if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()) {
                    let mat = world_mats.get(ni).copied().unwrap_or(Mat4::IDENTITY);
                    let skin_i = node.get("skin").and_then(|v| v.as_u64()).map(|s| s as usize);
                    mesh_instances.push((mi as usize, mat, skin_i));
                }
            }
        }
        if mesh_instances.is_empty() {
            for mi in 0..meshes.len() {
                mesh_instances.push((mi, Mat4::IDENTITY, None));
            }
        }

        let images = glb
            .doc
            .get("images")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let buffer_views = glb
            .doc
            .get("bufferViews")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);

        // Parallel PNG texture decoding across all CPU cores before GPU upload.
        let decoded_imgs: Vec<Option<crate::png_dec::DecodedImage>> = images
            .par_iter()
            .map(|img| {
                let bv_idx = img.get("bufferView")?.as_u64()? as usize;
                let bv = buffer_views.get(bv_idx)?;
                let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let len = bv.get("byteLength")?.as_u64()? as usize;
                if off.checked_add(len).is_none_or(|end| end > glb.bin.len()) {
                    return None;
                }
                decode_png(&glb.bin[off..off + len]).ok()
            })
            .collect();

        let mut tex_cache: HashMap<usize, Option<wgpu::TextureView>> = HashMap::new();
        for (idx, maybe_dec) in decoded_imgs.into_iter().enumerate() {
            let view = maybe_dec.map(|decoded| {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("glb-albedo-tex"),
                    size: wgpu::Extent3d {
                        width: decoded.width,
                        height: decoded.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &decoded.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(decoded.width * 4),
                        rows_per_image: Some(decoded.height),
                    },
                    wgpu::Extent3d {
                        width: decoded.width,
                        height: decoded.height,
                        depth_or_array_layers: 1,
                    },
                );
                tex.create_view(&wgpu::TextureViewDescriptor::default())
            });
            tex_cache.insert(idx, view);
        }

        let mut draws: Vec<GpuDraw> = Vec::new();
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);

        for (mesh_idx, model, node_skin_idx) in mesh_instances {
            let Some(mesh) = meshes.get(mesh_idx) else {
                continue;
            };
            let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
                continue;
            };
            let normal_mat = if model.determinant().abs() > 1e-8 {
                model.inverse().transpose()
            } else {
                Mat4::IDENTITY
            };

            for prim in prims {
                let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
                if mode != 4 {
                    continue; // only triangle lists
                }
                let Some(attrs) = prim.get("attributes") else {
                    continue;
                };
                let Some(pos_idx) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let pos = read_accessor_f32(glb, pos_idx as usize);
                let nv = pos.len() / 3;
                if nv < 3 {
                    continue;
                }

                let mut indices = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64())
                {
                    read_accessor_u32(glb, idx_acc as usize)
                } else {
                    (0..nv as u32).collect()
                };
                if indices.len() < 3 {
                    continue;
                }
                for idx in &mut indices {
                    if (*idx as usize) >= nv {
                        *idx = 0;
                    }
                }

                let normals = attrs
                    .get("NORMAL")
                    .and_then(|v| v.as_u64())
                    .map(|ni| read_accessor_f32(glb, ni as usize))
                    .filter(|n| n.len() >= nv * 3)
                    .unwrap_or_else(|| compute_vertex_normals(&pos, &indices));

                let uvs = attrs
                    .get("TEXCOORD_0")
                    .and_then(|v| v.as_u64())
                    .map(|ti| read_accessor_f32(glb, ti as usize))
                    .unwrap_or_default();

                let skin_len = node_skin_idx
                    .and_then(|si| skins.get(si))
                    .map(|s| s.joints.len())
                    .unwrap_or(0);
                let skin_base_opt = node_skin_idx.and_then(|si| {
                    let base = skin_offsets.get(si).copied()?;
                    if base + skin_len <= MAX_SKIN_MATS {
                        Some(base)
                    } else {
                        None
                    }
                });

                let joints_raw = if skin_base_opt.is_some() {
                    attrs
                        .get("JOINTS_0")
                        .and_then(|v| v.as_u64())
                        .map(|ji| read_accessor_f32(glb, ji as usize))
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let weights_raw = if skin_base_opt.is_some() {
                    attrs
                        .get("WEIGHTS_0")
                        .and_then(|v| v.as_u64())
                        .map(|wi| read_accessor_f32(glb, wi as usize))
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                let mut d_min = Vec3::splat(f32::INFINITY);
                let mut d_max = Vec3::splat(f32::NEG_INFINITY);
                let mut vertices = Vec::with_capacity(nv);
                for i in 0..nv {
                    let p = Vec3::new(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
                    let wp = model.transform_point3(p);
                    if wp.is_finite() {
                        bmin = bmin.min(wp);
                        bmax = bmax.max(wp);
                        d_min = d_min.min(wp);
                        d_max = d_max.max(wp);
                    }
                    let n = [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]];
                    let uv = if i * 2 + 1 < uvs.len() {
                        [uvs[i * 2], uvs[i * 2 + 1]]
                    } else {
                        [0.0, 0.0]
                    };
                    let mut j4 = [0u32; 4];
                    let mut w4 = [0.0f32; 4];
                    if !joints_raw.is_empty() && !weights_raw.is_empty() && i * 4 + 3 < joints_raw.len() && i * 4 + 3 < weights_raw.len() {
                        for k in 0..4 {
                            let ji = (joints_raw[i * 4 + k].round().max(0.0) as usize).min(skin_len.saturating_sub(1));
                            j4[k] = ji as u32;
                            w4[k] = weights_raw[i * 4 + k];
                        }
                    }
                    vertices.push(Vertex {
                        pos: [p.x, p.y, p.z],
                        normal: n,
                        uv,
                        joints: j4,
                        weights: w4,
                    });
                }
                let (sphere_center, sphere_radius) = if d_min.x <= d_max.x {
                    ((d_min + d_max) * 0.5, ((d_max - d_min).length() * 0.5).max(0.05))
                } else {
                    (Vec3::ZERO, 1.0)
                };

                // Material & baseColorTexture extraction
                let mat: Option<&Value> = prim
                    .get("material")
                    .and_then(|v| v.as_u64())
                    .and_then(|mi| materials.get(mi as usize));

                let mut base_color = if mat.is_some() {
                    [1.0f32, 1.0, 1.0, 1.0]
                } else {
                    [0.78f32, 0.78, 0.80, 1.0]
                };
                let mut metallic = 0.05f32;
                let mut roughness = 0.75f32;
                let mut is_blend = false;
                let mut double_sided = model.determinant() < 0.0;
                let mut alpha_cutoff = 0.0f32;
                let mut tex_view: Option<wgpu::TextureView> = None;

                if let Some(m) = mat {
                    if m.get("doubleSided").and_then(|v| v.as_bool()) == Some(true) {
                        double_sided = true;
                    }
                    if let Some(am) = m.get("alphaMode").and_then(|v| v.as_str()) {
                        match am {
                            "BLEND" => is_blend = true,
                            "MASK" => {
                                alpha_cutoff =
                                    m.get("alphaCutoff").and_then(|v| v.as_f64()).unwrap_or(0.5)
                                        as f32;
                            }
                            _ => {}
                        }
                    }
                    if let Some(pbr) = m.get("pbrMetallicRoughness") {
                        if let Some(bcf) = pbr.get("baseColorFactor").and_then(|v| v.as_array())
                            && bcf.len() >= 3
                        {
                            base_color[0] = bcf[0].as_f64().unwrap_or(1.0) as f32;
                            base_color[1] = bcf[1].as_f64().unwrap_or(1.0) as f32;
                            base_color[2] = bcf[2].as_f64().unwrap_or(1.0) as f32;
                            if bcf.len() >= 4 {
                                base_color[3] = bcf[3].as_f64().unwrap_or(1.0) as f32;
                            }
                        }
                        if let Some(mf) = pbr.get("metallicFactor").and_then(|v| v.as_f64()) {
                            metallic = mf as f32;
                        }
                        if let Some(rf) = pbr.get("roughnessFactor").and_then(|v| v.as_f64()) {
                            roughness = rf as f32;
                        }
                        if let Some(tex_idx) = pbr
                            .get("baseColorTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(|v| v.as_u64())
                            && let Some(src_idx) = textures
                                .get(tex_idx as usize)
                                .and_then(|t| t.get("source"))
                                .and_then(|v| v.as_u64())
                        {
                            tex_view = tex_cache
                                .get(&(src_idx as usize))
                                .and_then(|v| v.clone());
                        }
                    }
                }

                let has_texture = if tex_view.is_some() { 1.0 } else { 0.0 };
                let bound_view = tex_view.as_ref().unwrap_or(&self.white_tex_view);

                let vb = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("glb-vb"),
                        contents: bytemuck::cast_slice(&vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                let (ib, index_format) = if nv <= 65535 {
                    let idx16: Vec<u16> = indices.iter().map(|&v| v as u16).collect();
                    let buf = self
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("glb-ib16"),
                            contents: bytemuck::cast_slice(&idx16),
                            usage: wgpu::BufferUsages::INDEX,
                        });
                    (buf, wgpu::IndexFormat::Uint16)
                } else {
                    let buf = self
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("glb-ib32"),
                            contents: bytemuck::cast_slice(&indices),
                            usage: wgpu::BufferUsages::INDEX,
                        });
                    (buf, wgpu::IndexFormat::Uint32)
                };
                let skin_base_f = skin_base_opt.map(|b| b as f32).unwrap_or(-1.0);
                let draw_u = DrawUniforms {
                    model: model.to_cols_array_2d(),
                    normal_mat: normal_mat.to_cols_array_2d(),
                    base_color,
                    pbr_params: [metallic, roughness, has_texture, alpha_cutoff],
                    skin_params: [skin_base_f, 0.0, 0.0, 0.0],
                };
                let draw_ubuf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("glb-draw-u"),
                        contents: bytemuck::bytes_of(&draw_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("glb-draw-bg"),
                    layout: &self.draw_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: draw_ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(bound_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                    ],
                });

                draws.push(GpuDraw {
                    vb,
                    ib,
                    index_count: indices.len() as u32,
                    index_format,
                    bind_group,
                    is_blend,
                    double_sided,
                    is_skinned: skin_base_opt.is_some(),
                    sphere_center,
                    sphere_radius,
                });
            }
        }

        // Batch by (is_blend, double_sided) to minimize pipeline state switches.
        draws.sort_by_key(|d| (d.is_blend, d.double_sided));

        Ok(UploadedScene {
            draws,
            bmin,
            bmax,
            clips,
            skins,
            skin_offsets,
            pose_doc,
        })
    }

    fn resolve_post_shader(&mut self, shader_name: &str) -> Result<(String, Option<u32>)> {
        let trimmed = shader_name.trim();
        let key = if trimmed.is_empty() {
            "default".to_string()
        } else {
            trimmed.to_ascii_lowercase()
        };

        if let Some(mode_id) = self.registry.resolve_mode(&key) {
            return Ok((key, Some(mode_id)));
        }

        if self.registry.custom_source(&key).is_some() {
            self.ensure_custom_pipeline(&key)?;
            return Ok((key, None));
        }

        // Allow passing a direct `.wgsl` file path as `opts.shader`.
        let maybe_path = Path::new(trimmed);
        if maybe_path.is_file() {
            let info = self.registry.load_custom_file(maybe_path)?;
            self.custom_post_pipelines.remove(&info.name);
            self.ensure_custom_pipeline(&info.name)?;
            return Ok((info.name, None));
        }

        let avail: Vec<String> = self.registry.list().into_iter().map(|s| s.name).collect();
        bail!(
            "unknown shader '{}'; available shaders: {}",
            shader_name,
            avail.join(", ")
        )
    }

    fn ensure_custom_pipeline(&mut self, key: &str) -> Result<()> {
        if self.custom_post_pipelines.contains_key(key) {
            return Ok(());
        }
        let src = self
            .registry
            .custom_source(key)
            .ok_or_else(|| anyhow::anyhow!("custom shader '{key}' not found in registry"))?
            .to_string();

        self.device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(key),
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
            });
        let has_vertex = src.contains("@vertex");
        let (vs_mod, vs_entry) = if has_vertex {
            (&module, None)
        } else {
            (&self.post_vs_module, Some("vs_main"))
        };
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(key),
                layout: Some(&self.post_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: vs_mod,
                    entry_point: vs_entry,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: None,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });
        if let Some(err) = futures::executor::block_on(self.device.pop_error_scope()) {
            bail!("failed to build custom post-process pipeline '{key}': {err}");
        }
        self.custom_post_pipelines.insert(key.to_string(), pipeline);
        Ok(())
    }

    fn ensure_targets(&mut self, width: u32, height: u32) -> &RenderTargetCache {
        let rebuild = self
            .target_cache
            .as_ref()
            .is_none_or(|c| c.width != width || c.height != height);
        if rebuild {
            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let scene_color = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene-color-target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_color_view = scene_color.create_view(&wgpu::TextureViewDescriptor::default());

            let scene_depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene-depth-target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let scene_depth_view = scene_depth.create_view(&wgpu::TextureViewDescriptor::default());

            let post_color = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("post-color-target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let post_color_view = post_color.create_view(&wgpu::TextureViewDescriptor::default());

            let scene_ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene-uniform-buf"),
                size: std::mem::size_of::<SceneUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let init_ident: Vec<[f32; 4]> = vec![
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
            .into_iter()
            .cycle()
            .take(MAX_SKIN_MATS * 4)
            .collect();
            let skin_sbuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("skin-mats-storage"),
                    contents: bytemuck::cast_slice(&init_ident),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let post_ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("post-uniform-buf"),
                size: std::mem::size_of::<PostUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let scene_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scene_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: skin_sbuf.as_entire_binding(),
                    },
                ],
            });
            let post_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post-bg"),
                layout: &self.post_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&scene_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.clamp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&scene_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: post_ubuf.as_entire_binding(),
                    },
                ],
            });

            let unpadded_bpr = width * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-staging"),
                size: (padded_bpr as u64) * (height as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            self.target_cache = Some(RenderTargetCache {
                width,
                height,
                padded_bpr,
                _scene_color: scene_color,
                scene_color_view,
                _scene_depth: scene_depth,
                scene_depth_view,
                post_color,
                post_color_view,
                scene_ubuf,
                skin_sbuf,
                post_ubuf,
                scene_bg,
                post_bg,
                staging,
            });
        }
        self.target_cache.as_ref().unwrap()
    }

    fn extract_frustum_planes(vp: &Mat4) -> [Vec4; 6] {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let mut planes = [
            r3 + r0, // Left
            r3 - r0, // Right
            r3 + r1, // Bottom
            r3 - r1, // Top
            r2,      // Near (wgpu [0, 1] clip depth)
            r3 - r2, // Far
        ];
        for p in &mut planes {
            let n_len = p.truncate().length().max(1e-6);
            *p /= n_len;
        }
        planes
    }

    #[inline]
    fn sphere_in_frustum(planes: &[Vec4; 6], center: Vec3, radius: f32) -> bool {
        let r = radius * 1.05;
        for p in planes {
            if p.truncate().dot(center) + p.w < -r {
                return false;
            }
        }
        true
    }

    fn render_uploaded_view(
        &mut self,
        scene: &UploadedScene,
        opts: &RenderOptions,
        cam: &Camera,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, String)> {
        if width == 0 || height == 0 {
            bail!("render dimensions must be non-zero, got {width}x{height}");
        }
        let (resolved_name, builtin_mode) = self.resolve_post_shader(&opts.shader)?;

        let aspect = (width as f32) / (height as f32);
        let safe_target = if cam.target.is_finite() { cam.target } else { Vec3::ZERO };
        let safe_eye = if cam.eye.is_finite() && (safe_target - cam.eye).length_squared() > 1e-8 {
            cam.eye
        } else {
            safe_target + Vec3::new(0.0, 1.5, 4.0)
        };
        let forward = (safe_target - safe_eye).normalize_or_zero();
        let up = if forward.y.abs() > 0.995 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let view = Mat4::look_at_rh(safe_eye, safe_target, up);
        let near = cam.near.max(0.005);
        let far = cam.far.max(near + 1.0);
        let proj = Mat4::perspective_rh(cam.fovy_deg.clamp(10.0, 140.0).to_radians(), aspect, near, far);
        let view_proj = proj * view;
        let frustum = Self::extract_frustum_planes(&view_proj);

        let sky_lin = [
            srgb_to_linear(opts.sky_rgb[0]),
            srgb_to_linear(opts.sky_rgb[1]),
            srgb_to_linear(opts.sky_rgb[2]),
        ];
        let sun_dir = Vec3::new(0.55, 0.78, 0.42).normalize();
        let scene_u = SceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [cam.eye.x, cam.eye.y, cam.eye.z, opts.time_s],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            sky_color: [sky_lin[0], sky_lin[1], sky_lin[2], 1.0],
            ground_color: [0.16, 0.14, 0.11, 1.0],
        };
        let scene_radius = if scene.bmin.x <= scene.bmax.x && scene.bmin.is_finite() {
            ((scene.bmax - scene.bmin).length() * 0.5).max(1.0)
        } else {
            10.0
        };
        let post_u = PostUniforms {
            resolution: [
                width as f32,
                height as f32,
                1.0 / (width as f32),
                1.0 / (height as f32),
            ],
            params: [opts.time_s, opts.audio_level, opts.intensity, aspect],
            cam_planes: [near, far, scene_radius, 0.0],
            flags: [builtin_mode.unwrap_or(0), 0, 0, 0],
        };

        let skin_upload_data: Option<Vec<[f32; 16]>> = if !scene.skins.is_empty() {
            let world_mats = evaluate_pose_with_clip(
                &scene.pose_doc,
                scene.clips.get(opts.clip_idx),
                opts.clip_time_s,
            );
            let mut packed = Vec::new();
            for (si, sk) in scene.skins.iter().enumerate() {
                if scene.skin_offsets.get(si).copied().unwrap_or(MAX_SKIN_MATS) + sk.joints.len()
                    <= MAX_SKIN_MATS
                {
                    let sm = compute_skin_matrices(sk, &world_mats);
                    for m in sm {
                        packed.push(m.to_cols_array());
                    }
                }
            }
            if packed.is_empty() { None } else { Some(packed) }
        } else {
            None
        };

        let _ = self.ensure_targets(width, height);
        let targets = self.target_cache.as_ref().unwrap();
        self.queue
            .write_buffer(&targets.scene_ubuf, 0, bytemuck::bytes_of(&scene_u));
        self.queue
            .write_buffer(&targets.post_ubuf, 0, bytemuck::bytes_of(&post_u));
        if let Some(mats) = &skin_upload_data {
            self.queue
                .write_buffer(&targets.skin_sbuf, 0, bytemuck::cast_slice(mats));
        }

        let post_pipeline = if builtin_mode.is_some() {
            &self.post_builtin_pipeline
        } else {
            self.custom_post_pipelines
                .get(&resolved_name)
                .ok_or_else(|| anyhow::anyhow!("missing compiled custom pipeline '{resolved_name}'"))?
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render-encoder"),
            });

        // Pass 1: 3D Scene Color (Rgba8UnormSrgb) + Depth (Depth32Float) with frustum + backface culling
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.scene_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: sky_lin[0] as f64,
                            g: sky_lin[1] as f64,
                            b: sky_lin[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_bind_group(0, &targets.scene_bg, &[]);
            let mut current_state: Option<(bool, bool)> = None;
            for draw in &scene.draws {
                if !draw.is_skinned
                    && !Self::sphere_in_frustum(&frustum, draw.sphere_center, draw.sphere_radius)
                {
                    continue;
                }
                let st = (draw.is_blend, draw.double_sided);
                if current_state != Some(st) {
                    let pipe = if draw.is_blend {
                        &self.scene_pipeline_blend
                    } else if draw.double_sided {
                        &self.scene_pipeline_opaque_ds
                    } else {
                        &self.scene_pipeline_opaque
                    };
                    rpass.set_pipeline(pipe);
                    current_state = Some(st);
                }
                rpass.set_bind_group(1, &draw.bind_group, &[]);
                rpass.set_vertex_buffer(0, draw.vb.slice(..));
                rpass.set_index_buffer(draw.ib.slice(..), draw.index_format);
                rpass.draw_indexed(0..draw.index_count, 0, 0..1);
            }
        }

        // Pass 2: Fullscreen Post-Process (binding cached scene color + depth buffer)
        {
            let mut ppass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.post_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            ppass.set_pipeline(post_pipeline);
            ppass.set_bind_group(0, &targets.post_bg, &[]);
            ppass.draw(0..3, 0..1);
        }

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.post_color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            size,
        );

        self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        targets.staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu device poll failed: {e:?}"))?;
        rx.recv()
            .context("readback map channel closed")?
            .map_err(|e| anyhow::anyhow!("staging buffer map failed: {e:?}"))?;

        let mapped = targets.staging.slice(..).get_mapped_range();
        let w = width as usize;
        let h = height as usize;
        let row_stride = targets.padded_bpr as usize;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let row = &mapped[y * row_stride..y * row_stride + w * 4];
            for &px in row.as_chunks::<4>().0 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
        }
        drop(mapped);
        targets.staging.unmap();

        Ok((rgb, resolved_name))
    }

fn clamp_render_dims(w: u32, h: u32) -> (u32, u32) {
    (w.clamp(16, 4096), h.clamp(16, 4096))
}

fn write_atomic_png(out_png: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = out_png.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating parent directory {}", parent.display()))?;
    }
    let tmp = out_png.with_extension(format!("png.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing temp PNG {}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, out_png) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("renaming {} -> {}", tmp.display(), out_png.display()));
    }
    Ok(())
}

    /// Render a previously GPU-uploaded `UploadedScene` offscreen without re-uploading vertex buffers.
    pub fn render_uploaded(&mut self, uploaded: &UploadedScene, opts: &RenderOptions) -> Result<RenderResult> {
        let t0 = Instant::now();
        let (w, h) = Self::clamp_render_dims(opts.width, opts.height);
        let cam = opts.camera.clone().unwrap_or_else(|| {
            auto_camera(uploaded.bmin, uploaded.bmax, w, h, 35.0, 28.0)
        });
        let (rgb, shader_name) =
            self.render_uploaded_view(uploaded, opts, &cam, w, h)?;
        Ok(RenderResult {
            width: w,
            height: h,
            rgb,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            backend: self.backend_name.clone(),
            adapter_name: self.adapter_name.clone(),
            shader: shader_name,
        })
    }

    /// Render a `GlbDoc` offscreen into a tightly packed RGB8 frame with optional post-process shader.
    pub fn render_glb(&mut self, glb: &GlbDoc, opts: &RenderOptions) -> Result<RenderResult> {
        let t0 = Instant::now();
        let uploaded = self.upload_glb(glb)?;
        let mut res = self.render_uploaded(&uploaded, opts)?;
        res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(res)
    }

    /// Render 4 camera angles (Front 30°, 3/4 34°, Back 30°, Overview 54°) into a 2x2 stitched RGB buffer
    /// and write an encoded PNG via `prom_3d::png_enc::encode_rgb_png`.
    pub fn render_world_4panel_png(
        &mut self,
        glb: &GlbDoc,
        opts: &RenderOptions,
        out_png: &Path,
    ) -> Result<RenderResult> {
        let t0 = Instant::now();
        let panel_w = (opts.width / 2).clamp(32, 2048);
        let panel_h = (opts.height / 2).clamp(32, 2048);
        let out_w = panel_w * 2;
        let out_h = panel_h * 2;

        let uploaded = self.upload_glb(glb)?;

        // 4 canonical world inspection angles:
        // [0] Front 30°, [1] 3/4 34°, [2] Back 30°, [3] Overview 54°
        let angles: [(f32, f32, u32, u32); 4] = [
            (0.0, 30.0, 0, 0),
            (42.0, 34.0, panel_w, 0),
            (180.0, 30.0, 0, panel_h),
            (35.0, 54.0, panel_w, panel_h),
        ];

        let mut stitched = vec![0u8; (out_w as usize) * (out_h as usize) * 3];
        let mut shader_name = opts.shader.clone();

        for (az, el, ox, oy) in angles {
            let cam = auto_camera(uploaded.bmin, uploaded.bmax, panel_w, panel_h, az, el);
            let (panel_rgb, sname) =
                self.render_uploaded_view(&uploaded, opts, &cam, panel_w, panel_h)?;
            shader_name = sname;

            let pw = panel_w as usize;
            let ph = panel_h as usize;
            let ow = out_w as usize;
            for y in 0..ph {
                let src_start = y * pw * 3;
                let dst_start = ((oy as usize + y) * ow + (ox as usize)) * 3;
                stitched[dst_start..dst_start + pw * 3]
                    .copy_from_slice(&panel_rgb[src_start..src_start + pw * 3]);
            }
        }

        // Crisp 2px dark divider lines separating the 2x2 quadrants
        let ow = out_w as usize;
        let oh = out_h as usize;
        let mid_x = panel_w as usize;
        let mid_y = panel_h as usize;
        for y in 0..oh {
            for dx in [mid_x.saturating_sub(1), mid_x.min(ow - 1)] {
                let p = (y * ow + dx) * 3;
                stitched[p] = 18;
                stitched[p + 1] = 22;
                stitched[p + 2] = 28;
            }
        }
        for x in 0..ow {
            for dy in [mid_y.saturating_sub(1), mid_y.min(oh - 1)] {
                let p = (dy * ow + x) * 3;
                stitched[p] = 18;
                stitched[p + 1] = 22;
                stitched[p + 2] = 28;
            }
        }

        let png_bytes = encode_rgb_png(out_w, out_h, &stitched);
        Self::write_atomic_png(out_png, &png_bytes)?;

        Ok(RenderResult {
            width: out_w,
            height: out_h,
            rgb: stitched,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            backend: self.backend_name.clone(),
            adapter_name: self.adapter_name.clone(),
            shader: shader_name,
        })
    }

    /// Render a single targeted camera preset (`face`, `hands`, `feet`, `front`, `side`, `back`, `top`, `overview`) to PNG.
    pub fn render_preset_png(
        &mut self,
        glb: &GlbDoc,
        opts: &RenderOptions,
        preset: &str,
        out_png: &Path,
    ) -> Result<RenderResult> {
        let uploaded = self.upload_glb(glb)?;
        let (bmin, bmax) = (uploaded.bmin, uploaded.bmax);
        let h = (bmax.y - bmin.y).max(0.1);
        let sub_cam = match preset.trim().to_ascii_lowercase().as_str() {
            "face" | "head" => {
                let sub_min = Vec3::new(bmin.x, bmin.y + h * 0.72, bmin.z);
                auto_camera(sub_min, bmax, opts.width, opts.height, 12.0, 8.0)
            }
            "hands" | "arms" | "torso" => {
                let sub_min = Vec3::new(bmin.x, bmin.y + h * 0.38, bmin.z);
                let sub_max = Vec3::new(bmax.x, bmin.y + h * 0.68, bmax.z);
                auto_camera(sub_min, sub_max, opts.width, opts.height, 28.0, 14.0)
            }
            "feet" | "legs" | "ground" => {
                let sub_max = Vec3::new(bmax.x, bmin.y + h * 0.28, bmax.z);
                auto_camera(bmin, sub_max, opts.width, opts.height, 24.0, 16.0)
            }
            "side" => auto_camera(bmin, bmax, opts.width, opts.height, 90.0, 18.0),
            "back" => auto_camera(bmin, bmax, opts.width, opts.height, 180.0, 20.0),
            "top" => auto_camera(bmin, bmax, opts.width, opts.height, 0.0, 78.0),
            _ => auto_camera(bmin, bmax, opts.width, opts.height, 24.0, 22.0),
        };
        let mut o = opts.clone();
        o.camera = Some(sub_cam);
        let res = self.render_uploaded(&uploaded, &o)?;
        let png = encode_rgb_png(res.width, res.height, &res.rgb);
        Self::write_atomic_png(out_png, &png)?;
        Ok(res)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PngMetaStats {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f64,
    pub stddev_luma: f64,
    pub is_likely_blank: bool,
}

/// Zero-LLM pure-Rust PNG quality/blank-canvas analysis.
pub fn inspect_png_meta(png_bytes: &[u8]) -> Result<PngMetaStats> {
    let img = crate::png_dec::decode_png(png_bytes)?;
    let n = ((img.width as usize) * (img.height as usize)).max(1);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let (chunks, _) = img.rgba.as_chunks::<4>();
    for px in chunks {
        let l = 0.2126 * (px[0] as f64) + 0.7152 * (px[1] as f64) + 0.0722 * (px[2] as f64);
        sum += l;
        sum_sq += l * l;
    }
    let mean = sum / (n as f64);
    let var = (sum_sq / (n as f64) - mean * mean).max(0.0);
    let std = var.sqrt();
    Ok(PngMetaStats {
        width: img.width,
        height: img.height,
        mean_luma: mean,
        stddev_luma: std,
        is_likely_blank: std < 2.5,
    })
}

/// Stitch two PNGs side-by-side (`compare:<other>` visual diff helper) into RGB PNG bytes.
pub fn stitch_png_side_by_side(left_png: &[u8], right_png: &[u8]) -> Result<Vec<u8>> {
    let l = crate::png_dec::decode_png(left_png)?;
    let r = crate::png_dec::decode_png(right_png)?;
    let h = l.height.max(r.height);
    let w = l.width + 4 + r.width;
    let mut rgb = vec![24u8; (w as usize) * (h as usize) * 3];
    for y in 0..l.height {
        for x in 0..l.width {
            let si = ((y * l.width + x) as usize) * 4;
            let di = ((y * w + x) as usize) * 3;
            rgb[di..di + 3].copy_from_slice(&l.rgba[si..si + 3]);
        }
    }
    for y in 0..r.height {
        for x in 0..r.width {
            let si = ((y * r.width + x) as usize) * 4;
            let di = ((y * w + (l.width + 4 + x)) as usize) * 3;
            rgb[di..di + 3].copy_from_slice(&r.rgba[si..si + 3]);
        }
    }
    Ok(encode_rgb_png(w, h, &rgb))
}
