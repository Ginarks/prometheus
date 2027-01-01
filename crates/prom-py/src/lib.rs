//! PyO3 0.22 zero-GIL Python extension `_prom_rs` bridging Python into `prom-core`, `prom-3d`, and `prom-render`.
//!
//! All core logic is exposed both as plain Rust `pub` helpers (directly testable from Rust without
//! linking `libpython`) and as `#[pyfunction]` wrappers that release the GIL via `py.allow_threads`
//! for heavy I/O, mesh processing, procedural world generation, pose evaluation, and GPU rendering.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, bail};
use prom_3d::{ActorPlacement, WorldAudit};
use prom_core::{ConvVars, Lane, OnlineMode, Tier, detect_vram_mb, plan_swarm_mix, route_request};
use prom_render::{HeadlessRenderer, RenderOptions, RenderResult, builtin_shaders};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use serde_json::Value;

static RENDERER: OnceLock<Mutex<Option<HeadlessRenderer>>> = OnceLock::new();

// ---------------------------------------------------------------------------
// Pure Rust bridge helpers (callable directly from Rust tests & PyO3 wrappers)
// ---------------------------------------------------------------------------

/// Audit a world or composed scene GLB and return full terrain/actor QA metrics.
pub fn audit_world_glb(path: &Path) -> Result<WorldAudit> {
    prom_3d::audit_world_glb(path)
}

/// Generate a procedural hydraulic-eroded multi-biome world GLB and `.world.json` sidecar.
pub fn generate_world_glb(
    out_glb: &Path,
    biome: &str,
    seed: u64,
    size_m: f32,
    grid_res: usize,
    tex_size: usize,
    pad_frac: f32,
) -> Result<Value> {
    prom_3d::generate_world_glb(out_glb, biome, seed, size_m, grid_res, tex_size, pad_frac)
}

/// Convert raw placement tuples `(name, glb_path, x, z, yaw_deg, scale)` into `ActorPlacement`s.
pub fn build_placements(specs: &[(String, String, f32, f32, f32, f32)]) -> Vec<ActorPlacement> {
    specs
        .iter()
        .map(|(name, glb_path, x, z, yaw_deg, scale)| ActorPlacement {
            name: name.clone(),
            glb: PathBuf::from(glb_path),
            x: *x,
            z: *z,
            yaw_deg: *yaw_deg,
            scale: *scale,
        })
        .collect()
}

/// Losslessly ground and compose multiple actors onto a terrain world GLB.
pub fn compose_scene_glb(
    world_glb: &Path,
    placements: &[(String, String, f32, f32, f32, f32)],
    out_glb: &Path,
) -> Result<Value> {
    let actor_placements = build_placements(placements);
    prom_3d::compose_scene_glb(world_glb, &actor_placements, out_glb)
}

/// Evaluate world transform matrices (column-major 4x4 `[f32; 16]`) for every node in `glb_path`.
pub fn evaluate_pose(glb_path: &Path, clip_idx: usize, t_sec: f32) -> Result<Vec<[f32; 16]>> {
    let glb = prom_3d::parse_glb(glb_path)?;
    Ok(prom_3d::evaluate_pose(&glb, clip_idx, t_sec)
        .into_iter()
        .map(|m| m.to_cols_array())
        .collect())
}

/// Validate and normalize a conversation variable name against the security denylist.
///
/// Returns `(true, normalized_name)` if allowed, or `(false, error_reason)` if rejected.
pub fn conv_vars_validate(name: &str) -> (bool, String) {
    match ConvVars::validate_name(name) {
        Ok(normalized) => (true, normalized),
        Err(err) => (false, err),
    }
}

/// Deterministically expand `$VAR` / `${VAR}` references using a variable map subject to
/// `ConvVars` validation and normalization rules.
pub fn conv_vars_expand(vars_map: &HashMap<String, String>, text: &str) -> String {
    let mut cv = ConvVars::new();
    let mut pairs: Vec<(&String, &String)> = vars_map.iter().collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in pairs {
        let _ = cv.set(k, v);
    }
    cv.expand(text)
}

/// Convert recognized filesystem paths in `text` into clickable OSC 8 terminal hyperlinks.
pub fn linkify_paths(text: &str, force: Option<bool>, basename_only: bool) -> String {
    prom_core::linkify_paths(text, force, basename_only)
}

/// List all built-in programmable renderer shaders as `(name, mode_id, desc, custom)`.
pub fn list_shaders() -> Vec<(String, u32, String, bool)> {
    builtin_shaders()
        .into_iter()
        .map(|s| (s.name, s.mode_id, s.desc, s.custom))
        .collect()
}

/// Build validated `RenderOptions` for offscreen rendering.
pub fn build_render_options(
    width: u32,
    height: u32,
    shader: &str,
    time_s: f32,
    audio_level: f32,
    intensity: f32,
) -> Result<RenderOptions> {
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        bail!("render width and height must be within 1..=4096 (got {width}x{height})");
    }
    if !time_s.is_finite() || !audio_level.is_finite() || !intensity.is_finite() {
        bail!("render float options (time_s/audio_level/intensity) must be finite");
    }
    Ok(RenderOptions {
        width,
        height,
        shader: shader.trim().to_string(),
        time_s,
        audio_level: audio_level.clamp(0.0, 1.0),
        intensity: intensity.clamp(0.0, 4.0),
        ..RenderOptions::default()
    })
}

fn with_renderer<T>(f: impl FnOnce(&mut HeadlessRenderer) -> Result<T>) -> Result<T> {
    let lock = RENDERER.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.is_none() {
        *guard = Some(HeadlessRenderer::new()?);
    }
    let renderer = guard.as_mut().expect("headless renderer initialized");
    f(renderer)
}

/// Render a GLB offscreen to tightly packed RGB24 bytes using the cached `HeadlessRenderer`.
pub fn render_glb_rgb(glb_path: &Path, opts: &RenderOptions) -> Result<RenderResult> {
    let glb = prom_3d::parse_glb(glb_path)?;
    with_renderer(|renderer| renderer.render_glb(&glb, opts))
}

/// Render a 4-panel world overview PNG offscreen using the cached `HeadlessRenderer`.
pub fn render_world_4panel_png(
    glb_path: &Path,
    out_png: &Path,
    opts: &RenderOptions,
) -> Result<RenderResult> {
    let glb = prom_3d::parse_glb(glb_path)?;
    with_renderer(|renderer| renderer.render_world_4panel_png(&glb, opts, out_png))
}

// ---------------------------------------------------------------------------
// Python conversion helpers
// ---------------------------------------------------------------------------

fn anyhow_to_pyerr(err: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{err:#}"))
}

fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<PyObject> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_py(py)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_py(py))
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_py(py))
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_py(py))
            } else {
                Ok(py.None())
            }
        }
        Value::String(s) => Ok(s.into_py(py)),
        Value::Array(arr) => {
            let list = PyList::empty_bound(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new_bound(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn world_audit_to_py(py: Python<'_>, audit: &WorldAudit) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    dict.set_item("ok", audit.ok)?;
    dict.set_item("kind", &audit.kind)?;
    dict.set_item("grade", &audit.grade)?;
    dict.set_item("bounds_m", audit.bounds_m)?;
    dict.set_item("tris", audit.tris)?;
    dict.set_item("meshes", audit.meshes)?;
    dict.set_item("materials", audit.materials)?;
    dict.set_item("out_of_range_pbr", audit.out_of_range_pbr)?;
    dict.set_item("orphan_nodes", audit.orphan_nodes)?;
    dict.set_item("oob_indices", audit.oob_indices)?;
    dict.set_item("non_finite_verts", audit.non_finite_verts)?;
    dict.set_item("degenerate_tris", audit.degenerate_tris)?;
    dict.set_item("walkable_pct", audit.walkable_pct)?;
    dict.set_item("steep_pct", audit.steep_pct)?;
    dict.set_item("water_pct", audit.water_pct)?;
    dict.set_item("actors", audit.actors)?;

    let checks = PyList::empty_bound(py);
    for c in &audit.actor_checks {
        let cd = PyDict::new_bound(py);
        cd.set_item("name", &c.name)?;
        cd.set_item("xyz", c.xyz)?;
        cd.set_item("ground_delta_m", c.ground_delta_m)?;
        checks.append(cd)?;
    }
    dict.set_item("actor_checks", checks)?;
    dict.set_item("elapsed_ms", audit.elapsed_ms)?;
    Ok(dict.into_any().unbind())
}

fn render_rgb_to_py(py: Python<'_>, res: &RenderResult) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("rgb", PyBytes::new_bound(py, &res.rgb))?;
    dict.set_item("elapsed_ms", res.elapsed_ms)?;
    dict.set_item("backend", &res.backend)?;
    dict.set_item("adapter", &res.adapter_name)?;
    dict.set_item("shader", &res.shader)?;
    Ok(dict.into_any().unbind())
}

fn render_png_to_py(py: Python<'_>, out_png: &str, res: &RenderResult) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    dict.set_item("ok", true)?;
    dict.set_item("out_png", out_png)?;
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("elapsed_ms", res.elapsed_ms)?;
    dict.set_item("backend", &res.backend)?;
    dict.set_item("adapter", &res.adapter_name)?;
    dict.set_item("shader", &res.shader)?;
    Ok(dict.into_any().unbind())
}

// ---------------------------------------------------------------------------
// PyO3 `#[pyfunction]` wrappers (scoped allow for PyO3 0.22 macro codegen on Rust 2024)
// ---------------------------------------------------------------------------

#[allow(unsafe_op_in_unsafe_fn, clippy::useless_conversion)]
mod bindings {
    use super::*;

    #[pyfunction]
    #[pyo3(name = "audit_world_glb")]
    pub(super) fn py_audit_world_glb(py: Python<'_>, path: &str) -> PyResult<PyObject> {
        let glb_path = PathBuf::from(path);
        let audit = py
            .allow_threads(move || audit_world_glb(&glb_path))
            .map_err(anyhow_to_pyerr)?;
        world_audit_to_py(py, &audit)
    }

    #[pyfunction]
    #[pyo3(
        name = "generate_world_glb",
        signature = (
            out_glb,
            biome = "island",
            seed = 42,
            size_m = 64.0,
            grid_res = 96,
            tex_size = 512,
            pad_frac = 0.14
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn py_generate_world_glb(
        py: Python<'_>,
        out_glb: &str,
        biome: &str,
        seed: u64,
        size_m: f32,
        grid_res: usize,
        tex_size: usize,
        pad_frac: f32,
    ) -> PyResult<PyObject> {
        let out_path = PathBuf::from(out_glb);
        let biome_owned = biome.to_string();
        let meta = py
            .allow_threads(move || {
                generate_world_glb(
                    &out_path,
                    &biome_owned,
                    seed,
                    size_m,
                    grid_res,
                    tex_size,
                    pad_frac,
                )
            })
            .map_err(anyhow_to_pyerr)?;
        json_to_py(py, &meta)
    }

    #[pyfunction]
    #[pyo3(name = "compose_scene_glb")]
    pub(super) fn py_compose_scene_glb(
        py: Python<'_>,
        world_glb: &str,
        placements: Vec<(String, String, f32, f32, f32, f32)>,
        out_glb: &str,
    ) -> PyResult<PyObject> {
        let world_path = PathBuf::from(world_glb);
        let out_path = PathBuf::from(out_glb);
        let meta = py
            .allow_threads(move || compose_scene_glb(&world_path, &placements, &out_path))
            .map_err(anyhow_to_pyerr)?;
        json_to_py(py, &meta)
    }

    #[pyfunction]
    #[pyo3(name = "evaluate_pose", signature = (glb_path, clip_idx = 0, t_sec = 0.0))]
    pub(super) fn py_evaluate_pose(
        py: Python<'_>,
        glb_path: &str,
        clip_idx: usize,
        t_sec: f32,
    ) -> PyResult<Vec<[f32; 16]>> {
        let path = PathBuf::from(glb_path);
        py.allow_threads(move || evaluate_pose(&path, clip_idx, t_sec))
            .map_err(anyhow_to_pyerr)
    }

    #[pyfunction]
    #[pyo3(name = "conv_vars_validate")]
    pub(super) fn py_conv_vars_validate(name: &str) -> (bool, String) {
        conv_vars_validate(name)
    }

    #[pyfunction]
    #[pyo3(name = "conv_vars_expand")]
    pub(super) fn py_conv_vars_expand(vars_map: HashMap<String, String>, text: &str) -> String {
        conv_vars_expand(&vars_map, text)
    }

    #[pyfunction]
    #[pyo3(name = "linkify_paths", signature = (text, force = None, basename_only = false))]
    pub(super) fn py_linkify_paths(
        text: &str,
        force: Option<bool>,
        basename_only: bool,
    ) -> String {
        linkify_paths(text, force, basename_only)
    }

    #[pyfunction]
    #[pyo3(name = "list_shaders")]
    pub(super) fn py_list_shaders() -> Vec<(String, u32, String, bool)> {
        list_shaders()
    }

    #[pyfunction]
    #[pyo3(
        name = "render_glb_rgb",
        signature = (
            glb_path,
            width = 640,
            height = 480,
            shader = "default",
            time_s = 0.0,
            audio_level = 0.65,
            intensity = 1.0
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn py_render_glb_rgb(
        py: Python<'_>,
        glb_path: &str,
        width: u32,
        height: u32,
        shader: &str,
        time_s: f32,
        audio_level: f32,
        intensity: f32,
    ) -> PyResult<PyObject> {
        let opts = build_render_options(width, height, shader, time_s, audio_level, intensity)
            .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        let path = PathBuf::from(glb_path);
        let res = py
            .allow_threads(move || render_glb_rgb(&path, &opts))
            .map_err(anyhow_to_pyerr)?;
        render_rgb_to_py(py, &res)
    }

    #[pyfunction]
    #[pyo3(
        name = "render_world_4panel_png",
        signature = (
            glb_path,
            out_png,
            width = 480,
            height = 340,
            shader = "default",
            time_s = 0.0,
            audio_level = 0.65,
            intensity = 1.0
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn py_render_world_4panel_png(
        py: Python<'_>,
        glb_path: &str,
        out_png: &str,
        width: u32,
        height: u32,
        shader: &str,
        time_s: f32,
        audio_level: f32,
        intensity: f32,
    ) -> PyResult<PyObject> {
        let opts = build_render_options(width, height, shader, time_s, audio_level, intensity)
            .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        let in_path = PathBuf::from(glb_path);
        let out_path = PathBuf::from(out_png);
        let res = py
            .allow_threads(move || render_world_4panel_png(&in_path, &out_path, &opts))
            .map_err(anyhow_to_pyerr)?;
        render_png_to_py(py, out_png, &res)
    }

    #[pyfunction]
    #[pyo3(
        name = "plan_route",
        signature = (
            lane = "coding",
            tier = "caveman",
            online_mode = "hybrid",
            slots = 1,
            is_swarm = false
        )
    )]
    pub(super) fn py_plan_route(
        py: Python<'_>,
        lane: &str,
        tier: &str,
        online_mode: &str,
        slots: usize,
        is_swarm: bool,
    ) -> PyResult<PyObject> {
        let vram = detect_vram_mb();
        let dec = route_request(
            Lane::parse(lane),
            Tier::parse(tier),
            OnlineMode::parse(online_mode),
            vram,
            slots,
            is_swarm,
        );
        let val = serde_json::to_value(dec).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        json_to_py(py, &val)
    }

    #[pyfunction]
    #[pyo3(
        name = "plan_swarm_mix",
        signature = (
            objective,
            lanes = vec!["dory".to_string(), "coding".to_string(), "cyber".to_string(), "finance".to_string()],
            online_mode = "hybrid",
            workers = 8
        )
    )]
    pub(super) fn py_plan_swarm_mix(
        py: Python<'_>,
        objective: &str,
        lanes: Vec<String>,
        online_mode: &str,
        workers: usize,
    ) -> PyResult<PyObject> {
        let vram = detect_vram_mb();
        let parsed: Vec<Lane> = lanes.iter().map(|s| Lane::parse(s)).collect();
        let plan = plan_swarm_mix(objective, &parsed, OnlineMode::parse(online_mode), vram, workers);
        let val = serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        json_to_py(py, &val)
    }
}

#[pymodule]
fn _prom_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(bindings::py_audit_world_glb, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_generate_world_glb, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_compose_scene_glb, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_evaluate_pose, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_conv_vars_validate, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_conv_vars_expand, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_linkify_paths, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_list_shaders, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_render_glb_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_render_world_4panel_png, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_plan_route, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::py_plan_swarm_mix, m)?)?;
    Ok(())
}
