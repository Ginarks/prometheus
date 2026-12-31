//! Native `wgpu 27` Vulkan/GLES headless 3D GLB renderer + programmable WGSL post-process shaders.

pub mod png_dec;
pub mod renderer;
pub mod shaders;

pub use renderer::{
    Camera, HeadlessRenderer, PngMetaStats, RenderOptions, RenderResult, UploadedScene,
    inspect_png_meta, stitch_png_side_by_side,
};
pub use shaders::{ShaderInfo, ShaderRegistry, builtin_shaders, validate_wgsl};
