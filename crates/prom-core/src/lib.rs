pub mod bg_tasks;
pub mod conv_vars;
pub mod links;
pub mod models;
pub mod router;

pub use bg_tasks::{BackgroundTaskManager, TaskSnapshot, TaskStatus};
pub use conv_vars::{ConvVars, MAX_CONV_VARS, MAX_CONV_VAR_VALUE_CHARS};
pub use links::{linkify_paths, path_to_file_url, supports_osc8, term_link};
pub use models::{
    ModelInventory, default_model_roots, organize_model_symlinks, scan_local_models,
};
pub use router::{
    Lane, ModelSpec, OnlineMode, RouteDecision, SwarmPlan, SwarmWorkerSpec, Tier,
    build_llama_server_launch, catalog_for, compute_llama_parallel_slots, default_kv_cache_dir,
    default_llama_server_binary, detect_vram_mb, plan_swarm_mix, route_request, scan_remote_cache,
};
