//! Headless `wgpu 27` Vulkan/WGSL compute backend (`AMD RADV` + portable GPU compute).
//!
//! Runs fused quantized `Q8_0` GEMV (directly reading packed 34-byte GGML blocks from GPU
//! storage buffers via bit-exact WGSL `f16` decode) and `F32` matrix multiplication.

use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use wgpu::util::DeviceExt;

use crate::cpu_ref::{gemv_q8_0_cpu, matmul_f32_cpu};

pub const MATMUL_F32_WGSL: &str = r#"
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_t: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    var acc: f32 = 0.0;
    let a_base = row * dims.k;
    let b_base = col * dims.k;
    for (var p: u32 = 0u; p < dims.k; p = p + 1u) {
        acc = acc + a[a_base + p] * b_t[b_base + p];
    }
    c[row * dims.n + col] = acc;
}
"#;

pub const GEMV_Q8_0_WGSL: &str = r#"
struct GemvDims {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: GemvDims;
@group(0) @binding(1) var<storage, read> q8_words: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn read_u8(byte_idx: u32) -> u32 {
    let w = q8_words[byte_idx >> 2u];
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        return bitcast<f32>(sign | ((113u) << 23u)) * f32(mant) * 0.0009765625;
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7F800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= dims.rows) {
        return;
    }
    let row_byte_base = row * dims.blocks_per_row * 34u;
    var acc: f32 = 0.0;
    for (var b: u32 = 0u; b < dims.blocks_per_row; b = b + 1u) {
        let blk_off = row_byte_base + b * 34u;
        let d_bits = read_u8(blk_off) | (read_u8(blk_off + 1u) << 8u);
        let scale = half_to_f32(d_bits);
        var blk_dot: f32 = 0.0;
        let x_base = b * 32u;
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            let ub = read_u8(blk_off + 2u + i);
            let sb = select(i32(ub), i32(ub) - 256, ub >= 128u);
            blk_dot = blk_dot + f32(sb) * x_vec[x_base + i];
        }
        acc = acc + scale * blk_dot;
    }
    y_out[row] = acc;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct UniformDims {
    a: u32,
    b: u32,
    c: u32,
    pad: u32,
}

// SAFETY: UniformDims consists purely of tightly-packed `u32` fields with no padding.
unsafe impl bytemuck::Zeroable for UniformDims {}
unsafe impl bytemuck::Pod for UniformDims {}

#[derive(Debug, Clone, Serialize)]
pub struct ParityBenchReport {
    pub backend: String,
    pub adapter_name: String,
    pub f32_max_abs_err: f32,
    pub f32_gpu_ms: f64,
    pub q8_max_abs_err: f32,
    pub q8_gpu_ms: f64,
    pub q8_cpu_ms: f64,
    pub parity_ok: bool,
}

pub struct InferGpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub backend_name: String,
    pub adapter_name: String,
    matmul_pipe: wgpu::ComputePipeline,
    gemv_q8_pipe: wgpu::ComputePipeline,
}

fn validate_and_create_pipeline(
    device: &wgpu::Device,
    label: &str,
    src: &str,
) -> Result<wgpu::ComputePipeline> {
    let module_naga = naga::front::wgsl::parse_str(src)
        .map_err(|e| anyhow::anyhow!("WGSL parse failed ({label}): {e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let _ = validator
        .validate(&module_naga)
        .map_err(|e| anyhow::anyhow!("WGSL validation failed ({label}): {e:?}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    }))
}

fn request_adapter(backends: wgpu::Backends, fallback: bool) -> Option<wgpu::Adapter> {
    let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let prefs = if fallback {
        vec![wgpu::PowerPreference::None]
    } else {
        vec![wgpu::PowerPreference::HighPerformance, wgpu::PowerPreference::LowPower]
    };
    for pref in prefs {
        if let Ok(a) = futures::executor::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: pref,
            compatible_surface: None,
            force_fallback_adapter: fallback,
        })) {
            return Some(a);
        }
    }
    None
}

impl InferGpuEngine {
    pub fn new() -> Result<Self> {
        let adapter = request_adapter(wgpu::Backends::VULKAN, false)
            .or_else(|| request_adapter(wgpu::Backends::GL, false))
            .or_else(|| request_adapter(wgpu::Backends::VULKAN, true))
            .or_else(|| request_adapter(wgpu::Backends::all(), true))
            .context("no Vulkan/GL wgpu compute adapter found")?;
        let info = adapter.get_info();
        let backend_name = format!("{:?}", info.backend);
        let adapter_name = info.name.clone();

        let (device, queue) = futures::executor::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("prom-infer-device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
        ))
        .map_err(|e| anyhow::anyhow!("request_device on {adapter_name} failed: {e}"))?;

        let matmul_pipe = validate_and_create_pipeline(&device, "matmul_f32", MATMUL_F32_WGSL)?;
        let gemv_q8_pipe = validate_and_create_pipeline(&device, "gemv_q8_0", GEMV_Q8_0_WGSL)?;

        Ok(Self {
            device,
            queue,
            backend_name,
            adapter_name,
            matmul_pipe,
            gemv_q8_pipe,
        })
    }

    fn dispatch_and_read_f32(
        &self,
        pipeline: &wgpu::ComputePipeline,
        dims: UniformDims,
        lhs_bytes: &[u8],
        rhs_bytes: &[u8],
        out_elems: usize,
        wg: (u32, u32, u32),
    ) -> Result<Vec<f32>> {
        let out_size = (out_elems * 4) as u64;
        let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dims"),
            contents: bytemuck::bytes_of(&dims),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let b1 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lhs"),
            contents: lhs_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b2 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rhs"),
            contents: rhs_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg.0, wg.1, wg.2);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_size);
        self.queue.submit(Some(enc.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("wgpu poll failed: {e:?}"))?;
        rx.recv()
            .context("staging map channel closed")?
            .map_err(|e| anyhow::anyhow!("staging map failed: {e:?}"))?;

        let view = staging.slice(..).get_mapped_range();
        let res: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(res)
    }

    pub fn compute_matmul_f32(&self, a: &[f32], b_t: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m * k || b_t.len() != n * k {
            bail!("matmul dimension mismatch");
        }
        self.dispatch_and_read_f32(
            &self.matmul_pipe,
            UniformDims { a: m as u32, b: k as u32, c: n as u32, pad: 0 },
            bytemuck::cast_slice(a),
            bytemuck::cast_slice(b_t),
            m * n,
            ((n as u32).div_ceil(8), (m as u32).div_ceil(8), 1),
        )
    }

    pub fn compute_gemv_q8_0(&self, q8_bytes: &[u8], x: &[f32], rows: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(32) || x.len() != k {
            bail!("gemv_q8_0 requires k divisible by 32 and x.len() == k");
        }
        let blocks_per_row = k / 32;
        if q8_bytes.len() != rows * blocks_per_row * 34 {
            bail!("q8_bytes length mismatch");
        }
        let mut padded_q8 = q8_bytes.to_vec();
        while !padded_q8.len().is_multiple_of(4) {
            padded_q8.push(0);
        }
        self.dispatch_and_read_f32(
            &self.gemv_q8_pipe,
            UniformDims {
                a: rows as u32,
                b: k as u32,
                c: blocks_per_row as u32,
                pad: 0,
            },
            &padded_q8,
            bytemuck::cast_slice(x),
            rows,
            ((rows as u32).div_ceil(64), 1, 1),
        )
    }

    /// Run live GPU vs CPU numerical parity check & timing benchmark across F32 & Q8_0 kernels.
    pub fn run_parity_bench(&self) -> Result<ParityBenchReport> {
        let (m, k, n) = (32usize, 128usize, 64usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let b_t: Vec<f32> = (0..n * k).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let cpu_f32 = matmul_f32_cpu(&a, &b_t, m, k, n);
        let t_f32 = Instant::now();
        let gpu_f32 = self.compute_matmul_f32(&a, &b_t, m, k, n)?;
        let f32_gpu_ms = t_f32.elapsed().as_secs_f64() * 1000.0;
        let f32_max_abs_err = cpu_f32
            .iter()
            .zip(gpu_f32.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);

        let (rows, qk) = (512usize, 512usize);
        let x: Vec<f32> = (0..qk).map(|i| ((i % 19) as f32 - 9.0) * 0.06).collect();
        let mut q8_bytes = Vec::with_capacity(rows * (qk / 32) * 34);
        let f16_half = 0x3800u16; // 0.5 in f16
        for r in 0..rows {
            for b in 0..(qk / 32) {
                q8_bytes.extend_from_slice(&f16_half.to_le_bytes());
                for i in 0..32 {
                    let v = (((r + b + i) % 41) as i8) - 20;
                    q8_bytes.push(v as u8);
                }
            }
        }
        let t_cpu = Instant::now();
        let cpu_q8 = gemv_q8_0_cpu(&q8_bytes, &x, rows, qk);
        let q8_cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        let t_gpu = Instant::now();
        let gpu_q8 = self.compute_gemv_q8_0(&q8_bytes, &x, rows, qk)?;
        let q8_gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
        let q8_max_abs_err = cpu_q8
            .iter()
            .zip(gpu_q8.iter())
            .map(|(a_v, b_v)| (a_v - b_v).abs())
            .fold(0.0f32, f32::max);

        Ok(ParityBenchReport {
            backend: self.backend_name.clone(),
            adapter_name: self.adapter_name.clone(),
            f32_max_abs_err,
            f32_gpu_ms,
            q8_max_abs_err,
            q8_gpu_ms,
            q8_cpu_ms,
            parity_ok: f32_max_abs_err < 1e-3 && q8_max_abs_err < 1e-2,
        })
    }
}
