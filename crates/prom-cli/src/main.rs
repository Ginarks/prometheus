//! `prom`: high-speed Rust CLI for Prometheus 3D inspection, terrain gen, scene composition & async tasks.

use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

mod dash;
mod keybinds;
mod live_cmds;
mod live_tui;
mod tui_theme;
mod viewer;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::pose::{evaluate_pose_with_clip, load_clips};
use prom_3d::{ActorPlacement, audit_world_glb, compose_scene_glb, emit_kitty_rgb, generate_world_glb, parse_glb};
use prom_agent::{AgentEvent, AgentRuntime, ChatMessage, LlmClient, LlmEndpoint, builtin_tool_schemas};
use prom_core::{
    BackgroundTaskManager, ConvVars, Lane, OnlineMode, Tier, build_llama_server_launch,
    build_prom_infer_launch, prefer_prom_infer_engine,
    default_kv_cache_dir, default_model_roots, default_remote_cache_path, detect_vram_mb,
    linkify_paths, load_preferred_remote_model, load_ranked_remote_models,
    organize_model_symlinks, pick_best_remote_model, plan_swarm_mix, resolve_remote_api_key,
    resolve_remote_base_url, route_request, scan_local_models,
};
use prom_cua::{
    CuaAction, CuaSafetyPolicy, cua_brain_presets, detect_capabilities, draw_som_grid,
    execute_cua_action, spawn_detached_terminal,
};
use prom_render::{HeadlessRenderer, RenderOptions, builtin_shaders};

#[derive(Parser)]
#[command(name = "prom", about = "Prometheus-RS Multi-Window AI, CUA & 3D CLI (defaults to `prom live`)", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect & QA-audit any world or character GLB.
    Audit {
        glb: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Generate a procedural hydraulic-eroded multi-biome terrain GLB + .world.json.
    World {
        #[arg(long, default_value = "island")]
        biome: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 64.0)]
        size: f32,
        #[arg(long, default_value_t = 96)]
        res: usize,
        #[arg(long, default_value_t = 512)]
        tex_size: usize,
        #[arg(long, default_value_t = 0.14)]
        pad_frac: f32,
        #[arg(long)]
        out: PathBuf,
    },
    /// Ground and compose multiple actor GLBs onto a terrain GLB losslessly.
    Compose {
        world: PathBuf,
        #[arg(long = "actor", required = true)]
        actors: Vec<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Benchmark GLB parse, audit, pose evaluation & terrain generation.
    Bench {
        glb: PathBuf,
        #[arg(long, default_value_t = 50)]
        pose_iters: usize,
        #[arg(long, default_value_t = 3)]
        world_iters: usize,
    },
    /// Inspect/expand conversation variable state & OSC 8 links.
    Vars {
        #[arg(long = "set", value_name = "KEY=VAL")]
        sets: Vec<String>,
        #[arg(long)]
        expand: Option<String>,
    },
    /// Run a non-blocking background shell task (optional GPU semaphore).
    Bg {
        #[arg(long)]
        cmd: String,
        #[arg(long)]
        gpu: bool,
    },
    /// Render a GLB on GPU via Vulkan/wgpu 27 into PNG or Kitty terminal graphics.
    Render {
        glb: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 680)]
        height: u32,
        #[arg(long, default_value = "default")]
        shader: String,
        #[arg(long, default_value_t = 0.0)]
        time_s: f32,
        #[arg(long, default_value_t = 0.65)]
        audio: f32,
        #[arg(long, default_value_t = 1.0)]
        intensity: f32,
        #[arg(long)]
        panel4: bool,
        #[arg(long)]
        kitty: bool,
    },
    /// List available built-in WGSL shaders.
    Shaders,
    /// Interactive whole-screen zero-flicker Kitty / ANSI + Vulkan live 3D GLB viewer.
    View {
        glb: PathBuf,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value = "default")]
        shader: String,
        #[arg(long, default_value_t = 0)]
        cols: u16,
        #[arg(long, default_value_t = 0)]
        rows: u16,
        #[arg(long)]
        frames: Option<usize>,
        #[arg(long)]
        headless: bool,
        #[arg(long)]
        ansi: bool,
        #[arg(long)]
        kitty: bool,
        /// Start in compact 2-row HUD mode instead of full-screen cinema mode.
        #[arg(long)]
        compact: bool,
    },
    /// Native Vulkan semantic UI cockpit + Unix socket IPC (`UiSnapshot` / `UiAction`).
    Cockpit {
        #[arg(long)]
        glb: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value = "default")]
        shader: String,
        #[arg(long)]
        frames: Option<usize>,
        #[arg(long)]
        headless: bool,
        #[arg(long)]
        ansi: bool,
        #[arg(long)]
        kitty: bool,
    },
    /// Compute optimal tier/lane model routing & llama-server -np slots for this hardware.
    Route {
        #[arg(long, default_value = "coding")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value = "hybrid")]
        mode: String,
        #[arg(long, default_value_t = 1)]
        slots: usize,
        #[arg(long)]
        swarm: bool,
        #[arg(long)]
        json: bool,
    },
    /// Build a mixed-lane parallel swarm plan (coding, cyber, finance, dory).
    SwarmPlan {
        #[arg(long, default_value = "Build and audit features in parallel")]
        objective: String,
        #[arg(long, default_value = "dory,coding,cyber,finance")]
        lanes: String,
        #[arg(long, default_value = "hybrid")]
        mode: String,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long)]
        json: bool,
    },
    /// Scan local GGUFs + stale partials across ~/models, HF hub, and Ollama; optionally create organized symlinks.
    Models {
        #[arg(long)]
        organize: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Unified dual-pane Prometheus Command Center (GPU, NanoGPT ranked, local GGUFs, swarm, macros, CUA).
    Dash,
    /// Inspect or tune Linux AMDGPU watt cap & Ryzen CPU EPP sweet spot (`status`, `eco`, `overnight`, `auto`).
    Power {
        #[arg(default_value = "status")]
        mode: String,
    },
    /// List or live-sync price-ranked NanoGPT remote models (reads ~/.gintools/data/remote_models_cache.json).
    RemoteModels {
        #[arg(long)]
        sync: bool,
        #[arg(long, default_value = "tee")]
        lane: String,
        #[arg(long, default_value = "")]
        filter: String,
        #[arg(long, default_value_t = 25)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Inspect desktop Computer-Use capabilities, Dory/VLM brain presets, or dry-run an action / SoM grid.
    Cua {
        #[arg(long)]
        action: Option<String>,
        #[arg(long)]
        grid_test: Option<PathBuf>,
        /// Query live semantic UI tree from running `prom live` / `prom cockpit` via Unix socket IPC.
        #[arg(long)]
        ui: bool,
        #[arg(long)]
        allow_input: bool,
        #[arg(long)]
        json: bool,
    },
    /// Argus: all-seeing live desktop, UI IPC & voice watcher + visual overlay controller.
    Argus {
        /// Optional goal/instruction for Argus to execute across Prometheus UI & Hyprland.
        goal: Option<String>,
        /// Continuously poll desktop & UI state changes (`--polls N` to bound, or Ctrl+C).
        #[arg(long)]
        watch: bool,
        #[arg(long, default_value_t = 1)]
        polls: usize,
        #[arg(long, default_value_t = 500)]
        interval_ms: u64,
        /// Listen to microphone via speech-band pre-roll VAD -> Whisper before acting.
        #[arg(long)]
        voice: bool,
        #[arg(long, default_value_t = 8)]
        voice_secs: u64,
        /// Emit an on-screen visual overlay cue for a UI node ID or Hyprland window target.
        #[arg(long)]
        cue: Option<String>,
        /// Run continuously hands-free with warm Whisper + warm Dory + live desktop watch.
        #[arg(long)]
        daemon: bool,
        /// Show click-through Wayland layer-shell visual HUD overlay (bounding boxes & cursor reticle).
        #[arg(long)]
        overlay: bool,
        /// Bound `--daemon` loop iterations (0 = unlimited until Ctrl+C or saying "stop argus").
        #[arg(long, default_value_t = 0)]
        cycles: usize,
        /// Automatically speak Argus replies aloud via local TTS (`kokoro`, `piper`, `spd-say`, or `espeak-ng`).
        #[arg(long)]
        speak: bool,
        #[arg(long, default_value = "coding")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value = "offline")]
        mode: String,
        #[arg(long, default_value_t = 6)]
        max_steps: usize,
        /// Validate UI/desktop actions cleanly without mutating live UI or OS input.
        #[arg(long)]
        dry_run_cua: bool,
        /// Run the 12-scenario deterministic Argus CUA accuracy/speed/duplicate benchmark suite.
        #[arg(long)]
        bench: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect/test microphones, tune Whisper language/engine, download high-accuracy models, or record speech.
    Voice {
        /// Subcommand: `status`, `mic [list|all|test|<idx|name>]`, `lang <en|fr|auto>`, `engine <auto|local|cloud>`, `setup [turbo|medium|small|base]`, or `record [secs]`.
        args: Vec<String>,
    },
    /// Run a native Rust OpenAI-compatible agent turn (executes CUA actions live unless --dry-run-cua).
    Agent {
        prompt: String,
        #[arg(long, default_value = "dory-uncensored")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value = "offline")]
        mode: String,
        #[arg(long, default_value_t = 6)]
        max_steps: usize,
        /// Validate CUA GUI actions without actually clicking, typing, or launching windows.
        #[arg(long)]
        dry_run_cua: bool,
        /// Emit full JSON trace instead of clean terminal output.
        #[arg(long)]
        json: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Dual-pane live Prometheus session: streaming Main model + parallel Worker models, price-ranked NanoGPT catalog, macros & desktop OSD.
    Live {
        #[arg(long, default_value = "dory-uncensored")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value = "offline")]
        mode: String,
        #[arg(long, default_value_t = 8)]
        slots: usize,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 8)]
        max_steps: usize,
        /// Optional explicit MAIN model ID (e.g. TEE/qwen4-35b-a3b-uncensored).
        #[arg(long)]
        remote_model: Option<String>,
        /// Optional default WORKER model ID for the second pane.
        #[arg(long)]
        worker_model: Option<String>,
        /// Optional single prompt to stream live and exit cleanly.
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Optional path to a local .gguf checkpoint.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Use plain line-by-line streaming REPL instead of dual-pane TUI.
        #[arg(long)]
        plain: bool,
        /// Disable real mouse/keyboard/app-launch input (DryRun CUA).
        #[arg(long)]
        dry_run_cua: bool,
        /// Disable Hyprland desktop OSD notification toasts.
        #[arg(long)]
        no_osd: bool,
        /// Initial multi-window layout (`split`, `focus`, `wide`, `quad`).
        #[arg(long, default_value = "split")]
        layout: String,
        /// Resume a saved session by ID or `latest`.
        #[arg(long)]
        resume: Option<String>,
    },
    /// Manage encrypted E2EE vault (`status`, `unlock`, `seal`, `sync`, `lock`, `remote`).
    Vault {
        /// Action (`status`, `unlock`, `seal`, `sync`, `lock`, `remote`).
        #[arg(default_value = "status")]
        action: String,
        /// Optional passphrase (prefers `GIN_VAULT_PASSPHRASE` or cached `keyctl` `@u`).
        #[arg(long)]
        passphrase: Option<String>,
    },
    /// Consolidate unconsolidated verified traces & duplicate memories into `.prometheus/lessons.md`.
    Consolidate {
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        local_url: String,
    },
    /// Internal detached repeating heartbeat watchdog (`prom heartbeat-daemon`).
    #[command(hide = true)]
    HeartbeatDaemon {
        #[arg(long)]
        goal: String,
        #[arg(long, default_value_t = 45)]
        interval: u64,
        #[arg(long, default_value_t = 0)]
        max_ticks: usize,
    },
    /// Run offline local agent harness reliability benchmark (fuzzy edit, doom-loop breaker, observation masking, KG, PageRank).
    BenchHarness {
        #[arg(long)]
        json: bool,
    },
    /// Benchmark local/remote models (Raw vs Prometheus A/B) and compare against external harness baselines.
    BenchModels {
        /// Comma-separated models (e.g. `local,TEE/qwen4-35b-a3b-uncensored,TEE/gpt-oss-120b`).
        #[arg(long, default_value = "")]
        models: String,
        /// Evaluation mode (`ab`, `harness`, `raw`).
        #[arg(long, default_value = "ab")]
        mode: String,
        /// Task filter (`all`, `core`, `hard`, `bugfix`, `rust`, `3d`, `multifile`, `cli`, `rust_hard`, `rust_cargo`, `patch`).
        #[arg(long, default_value = "all")]
        tasks: String,
        /// Optional external JSONL benchmark dataset (SWE-bench / custom task specs).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Max tasks to execute from `--dataset`.
        #[arg(long)]
        limit: Option<usize>,
        /// Max tool steps per task (`2..=16`).
        #[arg(long, default_value_t = 8)]
        max_steps: usize,
        /// Local OpenAI-compatible URL when running `local`.
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        local_url: String,
        /// Register/update an external harness baseline (`model|harness|bench|score|cost|source`).
        #[arg(long)]
        add_baseline: Option<String>,
        /// Show recorded model eval history + external baseline comparison without running live calls.
        #[arg(long)]
        report: bool,
        /// List saved external baselines without running live calls.
        #[arg(long)]
        baselines: bool,
        #[arg(long)]
        json: bool,
    },
    /// Probe `prom-infer` Vulkan/RADV WGSL compute Q8_0 parity benchmark & inspect optional `.gguf` tensor layout.
    InferProbe {
        /// Optional path to a local `.gguf` model or first shard to index.
        #[arg(long)]
        gguf: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run a native pure-Rust + AMD Vulkan WGSL generation pass on a local Qwen3/Qwen4 GGUF model.
    InferRun {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 12)]
        max_tokens: usize,
        #[arg(long)]
        cpu: bool,
        #[arg(long)]
        json: bool,
    },
    /// Serve a local Qwen3/Qwen4 GGUF on AMD Vulkan (`wgpu`) via OpenAI `/v1/chat/completions` + SSE.
    InferServe {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8091")]
        bind: String,
        #[arg(long, default_value = "prom-infer-qwen3-4b")]
        name: String,
        #[arg(long)]
        cpu: bool,
        #[arg(long)]
        no_think: bool,
    },
    /// Monotonic hill-climb / test-time-compute optimization loop (keeps improvements, reverts regressions).
    HillClimb {
        #[arg(long)]
        goal: String,
        #[arg(long)]
        score_cmd: String,
        #[arg(long, default_value = "min")]
        dir: String,
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long, default_value_t = 6)]
        max_steps: usize,
        #[arg(long, default_value = "http://127.0.0.1:8091/v1")]
        local_url: String,
        #[arg(long, default_value = "local-qwen4-35b")]
        model: String,
        #[arg(long)]
        log: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Query the mined Philosopher's Stone corpora, Altar sacrifices queue, and rtk/caveman token savings (`status|search|queue|add|sacrifice|gain`).
    Stone {
        /// Subcommand + args (e.g. `status`, `search "compaction"`, `queue`, `sacrifice 1 | verified`)
        #[arg(trailing_var_arg = true)]
        args: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Launch local ROCm llama-server with optimized Dory, unified KV, FlashAttn & speculative flags.
    Serve {
        #[arg(long, default_value = "dory-uncensored")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value_t = 8)]
        slots: usize,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Optional path to a local .gguf checkpoint (auto-discovered via local model scan if omitted).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Custom llama-server executable path.
        #[arg(long)]
        bin: Option<PathBuf>,
        /// Print the exact resolved launch command without starting llama-server.
        #[arg(long)]
        dry_run: bool,
    },
}

fn resolve_local_gguf(lane: Lane, tier: Tier, explicit: Option<PathBuf>) -> Option<PathBuf> {
    if explicit.is_some() {
        return explicit;
    }
    let inv = scan_local_models(&default_model_roots());
    let mut best: Option<(i32, PathBuf)> = None;
    for m in inv.models {
        let mrole = m.role.to_ascii_lowercase();
        let mname = m.name.to_ascii_lowercase();
        let score: i32 = match lane {
            Lane::Dory => if mrole == "dory" { 100 } else { 0 },
            Lane::DoryUncensored => if mrole == "dory-uncensored" { 100 } else { 0 },
            Lane::Coding | Lane::Cyber | Lane::Finance => {
                if tier == Tier::Xl {
                    if mname.contains("swift-qwen4-35b") || (mname.contains("qwen4-35b") && mname.contains("iq4")) {
                        120
                    } else if mname.contains("mistral-5") {
                        115
                    } else if mname.contains("qwen4-35b") {
                        110
                    } else if mname.contains("qwen3-30b") {
                        105
                    } else if mrole == lane.as_str() {
                        60
                    } else if mname.contains("qwen") {
                        40
                    } else {
                        0
                    }
                } else if mrole == lane.as_str() {
                    90
                } else if mname.contains("qwen") && m.size_gib <= 10.0 {
                    85
                } else if mname.contains("qwen") {
                    50
                } else {
                    0
                }
            }
            Lane::Uncensored => {
                if mname.contains("swift-qwen4-35b") {
                    120
                } else if mname.contains("mistral-5") {
                    115
                } else if mname.contains("qwen4-35b") {
                    110
                } else if mrole == "uncensored" {
                    80
                } else if mrole == "dory-uncensored" {
                    70
                } else {
                    0
                }
            }
            Lane::Tee => 0,
        };
        if score > best.as_ref().map(|(s, _)| *s).unwrap_or(0) {
            best = Some((score, PathBuf::from(m.path)));
        }
    }
    best.map(|(_, p)| p)
}

struct ManagedServer(Option<std::process::Child>);
impl Drop for ManagedServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

async fn ensure_live_server(
    client: &LlmClient,
    route: &prom_core::RouteDecision,
    host: &str,
    port: u16,
    explicit_model: Option<PathBuf>,
) -> Result<ManagedServer> {
    if route.is_remote {
        return Ok(ManagedServer(None));
    }
    let local_url = format!("http://{host}:{port}/v1");
    if client.probe_health(&local_url).await {
        if let Some(served) = client.probe_server_model(&local_url).await {
            let want = route.model.id.split('#').next().unwrap_or(&route.model.id);
            if !served.to_ascii_lowercase().contains(&want.split('/').next_back().unwrap_or(want).to_ascii_lowercase()) {
                eprintln!("[prom live] note: {local_url} is already serving '{served}' (requested '{want}')");
            }
        }
        return Ok(ManagedServer(None));
    }
    let gguf = resolve_local_gguf(route.lane, route.tier, explicit_model);
    let cache_dir = default_kv_cache_dir();
    if let Some(dir) = &cache_dir {
        let _ = std::fs::create_dir_all(dir);
    }
    let use_prom_infer = prefer_prom_infer_engine(gguf.as_deref());
    let (cmd_bin, args, envs) = if use_prom_infer && let Some(gp) = gguf.as_deref() {
        build_prom_infer_launch(route, host, port, gp)
    } else {
        build_llama_server_launch(route, host, port, gguf.as_deref(), cache_dir.as_deref(), None)
    };
    let log_path = PathBuf::from(if use_prom_infer {
        "/tmp/prom_infer_server.log"
    } else {
        "/tmp/prom_llama_server.log"
    });
    let log_out = std::fs::File::create(&log_path)?;
    let log_err = log_out.try_clone()?;

    eprintln!(
        "[prom live] auto-starting local {} server on http://{host}:{port}/v1 (logs: {})...",
        if use_prom_infer { "prom-infer" } else { "Dory" },
        log_path.display()
    );
    let mut cmd = std::process::Command::new(&cmd_bin);
    cmd.args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_out))
        .stderr(std::process::Stdio::from(log_err));
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn()?;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(60) {
        if let Some(st) = child.try_wait()? {
            let tail = std::fs::read_to_string(&log_path).unwrap_or_default();
            bail!("llama-server exited early ({st}):\n{tail}");
        }
        if client.probe_health(&local_url).await {
            eprintln!("[prom live] server ready in {:.2}s", t0.elapsed().as_secs_f64());
            return Ok(ManagedServer(Some(child)));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let _ = child.kill();
    bail!("timed out waiting for llama-server on http://{host}:{port}/health (see /tmp/prom_llama_server.log)");
}

fn parse_actor_spec(raw: &str, idx: usize) -> Result<ActorPlacement> {
    // Format: <path>[@x,z][@yaw=deg]
    let parts: Vec<&str> = raw.split('@').collect();
    let glb_path = PathBuf::from(parts[0]);
    if !glb_path.exists() {
        bail!("actor GLB not found: {}", glb_path.display());
    }
    let mut x = 0.0f32;
    let mut z = 0.0f32;
    let mut yaw_deg = 0.0f32;
    for part in &parts[1..] {
        if let Some(v) = part.strip_prefix("yaw=") {
            yaw_deg = v.parse()?;
        } else if let Some((xs, zs)) = part.split_once(',') {
            x = xs.parse()?;
            z = zs.parse()?;
        }
    }
    let name = glb_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| format!("{s}_{idx}"))
        .unwrap_or_else(|| format!("Actor_{idx}"));
    Ok(ActorPlacement {
        name,
        glb: glb_path,
        x,
        z,
        yaw_deg,
        scale: 1.0,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_mode = std::fs::read_to_string(prom_core::default_settings_path())
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("online_mode").and_then(|m| m.as_str()).map(str::to_string))
        .unwrap_or_else(|| "online".to_string());
    let cmd = cli.cmd.unwrap_or(Command::Live {
        lane: "dory-uncensored".into(),
        tier: "caveman".into(),
        mode: default_mode,
        slots: 8,
        host: "127.0.0.1".into(),
        port: 8080,
        max_steps: 8,
        remote_model: None,
        worker_model: None,
        prompt: None,
        model: None,
        plain: false,
        dry_run_cua: false,
        no_osd: false,
        layout: "split".into(),
        resume: None,
    });
    match cmd {
        Command::Audit { glb, json } => {
            let report = audit_world_glb(&glb)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let s = serde_json::to_string_pretty(&report)?;
                println!("{}", linkify_paths(&s, None, false));
            }
        }
        Command::World {
            biome,
            seed,
            size,
            res,
            tex_size,
            pad_frac,
            out,
        } => {
            let meta = generate_world_glb(&out, &biome, seed, size, res, tex_size, pad_frac)?;
            println!("{}", serde_json::to_string_pretty(&meta)?);
        }
        Command::Compose { world, actors, out } => {
            let placements: Vec<ActorPlacement> = actors
                .iter()
                .enumerate()
                .map(|(i, s)| parse_actor_spec(s, i))
                .collect::<Result<_>>()?;
            let meta = compose_scene_glb(&world, &placements, &out)?;
            println!("{}", serde_json::to_string_pretty(&meta)?);
        }
        Command::Bench {
            glb,
            pose_iters,
            world_iters,
        } => {
            let t0 = Instant::now();
            let doc = parse_glb(&glb)?;
            let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let audit = audit_world_glb(&glb)?;
            let audit_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let clips = load_clips(&doc);
            let t2 = Instant::now();
            let mut node_count = 0usize;
            for i in 0..pose_iters {
                let w = evaluate_pose_with_clip(&doc, clips.first(), (i as f32) * 0.033);
                node_count = w.len();
            }
            let pose_total_ms = t2.elapsed().as_secs_f64() * 1000.0;

            let tmp_world = std::env::temp_dir().join("prom_rs_bench_world.glb");
            let t3 = Instant::now();
            for i in 0..world_iters {
                let _ = generate_world_glb(&tmp_world, "island", 42 + i as u64, 64.0, 96, 512, 0.14)?;
            }
            let world_avg_ms = (t3.elapsed().as_secs_f64() * 1000.0) / world_iters.max(1) as f64;
            let _ = std::fs::remove_file(&tmp_world);
            let _ = std::fs::remove_file(tmp_world.with_extension("world.json"));

            let summary = serde_json::json!({
                "glb": glb.display().to_string(),
                "tris": audit.tris,
                "actors": audit.actors,
                "parse_ms": (parse_ms * 100.0).round() / 100.0,
                "audit_ms": (audit_ms * 100.0).round() / 100.0,
                "clips": clips.len(),
                "nodes": node_count,
                "pose_per_call_ms": ((pose_total_ms / pose_iters.max(1) as f64) * 1000.0).round() / 1000.0,
                "world_96x512_avg_ms": (world_avg_ms * 100.0).round() / 100.0,
                "grade": audit.grade,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Command::Vars { sets, expand } => {
            let mut vars = ConvVars::default();
            for kv in sets {
                if let Some((k, v)) = kv.split_once('=') {
                    let _ = vars.set(k, v);
                }
            }
            if let Some(txt) = expand {
                println!("{}", vars.expand(&txt));
            } else {
                let map: std::collections::BTreeMap<&str, &str> = vars.iter().collect();
                println!("{}", serde_json::to_string_pretty(&map)?);
            }
        }
        Command::Bg { cmd, gpu } => {
            let mgr = BackgroundTaskManager::new("/tmp/gin_tasks");
            let snap = mgr.start_cmd(&cmd, None, gpu, 30_000).await?;
            println!("{}", serde_json::to_string_pretty(&snap)?);
        }
        Command::Render {
            glb,
            out,
            width,
            height,
            shader,
            time_s,
            audio,
            intensity,
            panel4,
            kitty,
        } => {
            let doc = parse_glb(&glb)?;
            let mut renderer = HeadlessRenderer::new()?;
            let opts = RenderOptions {
                width,
                height,
                shader,
                time_s,
                audio_level: audio,
                intensity,
                ..Default::default()
            };
            let res = if panel4 {
                let target = out.clone().unwrap_or_else(|| glb.with_extension("png"));
                renderer.render_world_4panel_png(&doc, &opts, &target)?
            } else {
                let r = renderer.render_glb(&doc, &opts)?;
                if let Some(target) = &out {
                    let png = encode_rgb_png(r.width, r.height, &r.rgb);
                    std::fs::write(target, png)?;
                }
                r
            };
            if kitty {
                print!("{}", emit_kitty_rgb(&res.rgb, res.width, res.height, 77, 80, 28));
            } else {
                let meta = serde_json::json!({
                    "ok": true,
                    "glb": glb.display().to_string(),
                    "out": out.as_ref().map(|p| p.display().to_string()),
                    "width": res.width,
                    "height": res.height,
                    "elapsed_ms": (res.elapsed_ms * 100.0).round() / 100.0,
                    "backend": res.backend,
                    "adapter": res.adapter_name,
                    "shader": res.shader,
                });
                println!("{}", serde_json::to_string_pretty(&meta)?);
            }
        }
        Command::Shaders => {
            println!("{}", serde_json::to_string_pretty(&builtin_shaders())?);
        }
        Command::View {
            glb,
            width,
            height,
            shader,
            cols,
            rows,
            frames,
            headless,
            ansi,
            kitty,
            compact,
        } => {
            let force_kitty = if kitty {
                Some(true)
            } else if ansi {
                Some(false)
            } else {
                None
            };
            let meta = viewer::run_kitty_viewer(
                &glb,
                &viewer::ViewerConfig {
                    width,
                    height,
                    initial_shader: shader,
                    cols,
                    rows,
                    max_frames: frames,
                    headless,
                    force_kitty,
                    big_screen: !compact,
                },
            )?;
            if headless {
                println!("{}", serde_json::to_string_pretty(&meta)?);
            }
        }
        Command::Cockpit {
            glb,
            width,
            height,
            shader,
            frames,
            headless,
            ansi,
            kitty,
        } => {
            let force_kitty = if kitty {
                Some(true)
            } else if ansi {
                Some(false)
            } else {
                None
            };
            let meta = viewer::run_cockpit_viewer(
                glb.as_deref(),
                &viewer::ViewerConfig {
                    width,
                    height,
                    initial_shader: shader,
                    cols: 0,
                    rows: 0,
                    max_frames: frames,
                    headless,
                    force_kitty,
                    big_screen: true,
                },
            )?;
            if headless {
                println!("{}", serde_json::to_string_pretty(&meta)?);
            }
        }
        Command::Route {
            lane,
            tier,
            mode,
            slots,
            swarm,
            json,
        } => {
            let vram = detect_vram_mb();
            let dec = route_request(
                Lane::parse(&lane),
                Tier::parse(&tier),
                OnlineMode::parse(&mode),
                vram,
                slots,
                swarm,
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&dec)?);
            } else {
                let target = if dec.is_remote {
                    if dec.model.tee_protected { "TEE REMOTE" } else { "REMOTE" }
                } else {
                    "LOCAL"
                };
                print!(
                    "{}",
                    tui_theme::cli_header(
                        "PROM ROUTE",
                        &format!("{} · {} · {}", dec.lane.as_str(), dec.tier.as_str(), dec.online_mode.as_str())
                    )
                );
                print!(
                    "{}",
                    tui_theme::format_kv_card(
                        target,
                        &[
                            ("Model", dec.model.id.clone()),
                            ("VRAM", format!("{} MiB", dec.gpu_vram_mb)),
                            ("Parallel Slots", dec.parallel_slots.to_string()),
                            ("Strip Memories", dec.strip_local_memories.to_string()),
                            ("Reason", dec.reason.clone()),
                            ("Notes", dec.model.notes.clone()),
                        ],
                        88,
                    )
                );
            }
        }
        Command::SwarmPlan {
            objective,
            lanes,
            mode,
            workers,
            json,
        } => {
            let vram = detect_vram_mb();
            let parsed_lanes: Vec<Lane> = lanes
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(Lane::parse)
                .collect();
            let plan = plan_swarm_mix(&objective, &parsed_lanes, OnlineMode::parse(&mode), vram, workers);
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print!(
                    "{}",
                    tui_theme::cli_header(
                        "PROM SWARM",
                        &format!(
                            "{} workers · {} local · {} remote TEE · {} MiB est VRAM",
                            plan.total_workers,
                            plan.local_shared_slots,
                            plan.remote_workers,
                            plan.estimated_local_vram_mb
                        )
                    )
                );
                println!("\x1b[38;5;245m  Objective: {}\x1b[0m", plan.objective);
                for w in &plan.workers {
                    let badge = if !w.route.is_remote {
                        tui_theme::pill_badge("LOCAL")
                    } else if w.route.model.tee_protected {
                        tui_theme::pill_badge("TEE")
                    } else {
                        tui_theme::pill_badge("REMOTE")
                    };
                    println!(
                        "  \x1b[1;36m{:<18}\x1b[0m {badge} {:<32} \x1b[38;5;245m{}\x1b[0m",
                        w.worker_id,
                        tui_theme::short_model(&w.route.model.id),
                        w.role
                    );
                }
            }
        }
        Command::Models { organize, json } => {
            let inv = scan_local_models(&default_model_roots());
            let links = if let Some(dir) = &organize {
                Some(organize_model_symlinks(&inv, dir)?)
            } else {
                None
            };
            if json {
                let out = serde_json::json!({
                    "inventory": inv,
                    "organized_links": links,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                print!(
                    "{}",
                    tui_theme::cli_header(
                        "LOCAL MODELS",
                        &format!(
                            "{} GGUFs · {:.1} GiB · {} stale partials",
                            inv.models.len(),
                            inv.total_unique_gib,
                            inv.stale_files.len()
                        )
                    )
                );
                for m in &inv.models {
                    println!(
                        "  \x1b[1;32m{:<16}\x1b[0m {:>6.2}G  {}",
                        m.role, m.size_gib, m.name
                    );
                }
                if let Some(ls) = links {
                    println!("\x1b[1;36m  Organized {} symlinks.\x1b[0m", ls.len());
                }
            }
        }
        Command::Dash => {
            let client = LlmClient::new()?;
            if let dash::DashAction::LaunchLive { mode, remote_model } =
                dash::run_dash(&client).await?
            {
                let api_key = resolve_remote_api_key();
                let cached = load_ranked_remote_models(&default_remote_cache_path());
                let route = route_request(Lane::DoryUncensored, Tier::Caveman, mode, detect_vram_mb(), 8, false);
                let main_ep = if let Some(rm) = remote_model {
                    LlmEndpoint::remote_model(rm, api_key.clone())
                } else if mode == OnlineMode::Online {
                    if let Some(pref) = load_preferred_remote_model() {
                        LlmEndpoint::remote_model(pref, api_key.clone())
                    } else if let Some(best) = pick_best_remote_model(&cached, Lane::Coding, Tier::Caveman) {
                        LlmEndpoint::remote_model(best.id, api_key.clone())
                    } else {
                        LlmEndpoint::from_route(&route, api_key.clone())
                    }
                } else {
                    LlmEndpoint::from_route(&route, None)
                };
                let worker_ep = cached
                    .iter()
                    .find(|m| m.is_tee && m.id != main_ep.model)
                    .map(|m| LlmEndpoint::remote_model(m.id.clone(), api_key.clone()))
                    .unwrap_or_else(|| main_ep.clone());
                let _managed = if !main_ep.is_remote {
                    ensure_live_server(&client, &route, "127.0.0.1", 8080, None).await?
                } else {
                    ManagedServer(None)
                };
                live_tui::run_live_tui(
                    live_tui::LiveTuiConfig {
                        lane: Lane::DoryUncensored,
                        tier: Tier::Caveman,
                        mode,
                        local_base_url: "http://127.0.0.1:8080/v1".into(),
                        main_endpoint: main_ep,
                        worker_endpoint: worker_ep,
                        api_key,
                        max_steps: 8,
                        cua_policy: CuaSafetyPolicy::AllowInput,
                        osd_enabled: true,
                        initial_layout: live_tui::LayoutMode::Split,
                        resume_id: None,
                    },
                    client,
                )
                .await?;
            }
        }
        Command::Power { mode } => {
            println!("{}", live_cmds::run_power_cmd(&mode));
        }
        Command::RemoteModels {
            sync,
            lane,
            filter,
            limit,
            json,
        } => {
            let api_key = resolve_remote_api_key();
            let models = if sync {
                let client = LlmClient::new()?;
                let base = resolve_remote_base_url();
                client
                    .fetch_nanogpt_models(&base, api_key.as_deref(), &lane, false, limit.max(1), true)
                    .await?
            } else {
                load_ranked_remote_models(&default_remote_cache_path())
            };
            let needle = filter.trim().to_ascii_lowercase();
            let shown: Vec<_> = models
                .into_iter()
                .filter(|m| {
                    needle.is_empty()
                        || m.id.to_ascii_lowercase().contains(&needle)
                        || m.name.to_ascii_lowercase().contains(&needle)
                        || m.badges().to_ascii_lowercase().contains(&needle)
                })
                .take(limit.max(1))
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&shown)?);
            } else {
                print!(
                    "{}",
                    tui_theme::cli_header(
                        "NANOGPT RANKED",
                        &format!(
                            "{} shown · key={} · sorted by prompt+completion $/M",
                            shown.len(),
                            if api_key.is_some() { "set" } else { "unset" }
                        )
                    )
                );
                for (i, m) in shown.iter().enumerate() {
                    let ctx = tui_theme::format_ctx(m.context_length);
                    let badge = if m.is_tee {
                        "\x1b[1;36m"
                    } else if m.is_uncensored {
                        "\x1b[38;5;215m"
                    } else {
                        "\x1b[38;5;252m"
                    };
                    println!(
                        "  \x1b[38;5;244m#{:<2}\x1b[0m \x1b[1;32m{:>12}\x1b[0m \x1b[38;5;246m{:>4}\x1b[0m  {badge}{:<38}\x1b[0m \x1b[38;5;245m[{}]\x1b[0m",
                        i + 1,
                        m.price_label(),
                        ctx,
                        m.id,
                        m.badges()
                    );
                }
            }
        }
        Command::Cua {
            action,
            grid_test,
            ui,
            allow_input,
            json,
        } => {
            if let Some(out_png) = grid_test {
                let (w, h) = (640u32, 360u32);
                let mut rgb = vec![28u8; (w * h * 3) as usize];
                let anchors = draw_som_grid(&mut rgb, w, h, 4, 3);
                std::fs::write(&out_png, encode_rgb_png(w, h, &rgb))?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "grid_png": out_png.display().to_string(),
                        "anchors": anchors,
                    }))?
                );
            } else if ui {
                let sock = prom_cua::default_ui_socket_path();
                if let Ok(resp) = prom_cua::request_ui_ipc(&sock, &prom_cua::UiIpcRequest::GetSnapshot) {
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                } else {
                    let snap = prom_cua::read_ui_snapshot()?;
                    println!("{}", serde_json::to_string_pretty(&snap)?);
                }
            } else if let Some(act_raw) = action {
                let raw_val: serde_json::Value = serde_json::from_str(&act_raw)?;
                if raw_val.get("op").is_some() {
                    let ui_act: prom_cua::UiAction = serde_json::from_value(raw_val)?;
                    let sock = prom_cua::default_ui_socket_path();
                    if !allow_input {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "ok": true,
                                "dry_run": true,
                                "socket": sock,
                                "ui_action": ui_act,
                            }))?
                        );
                    } else {
                        let resp = prom_cua::request_ui_ipc(
                            &sock,
                            &prom_cua::UiIpcRequest::Dispatch { action: ui_act },
                        )?;
                        println!("{}", serde_json::to_string_pretty(&resp)?);
                    }
                } else {
                    let act: CuaAction = serde_json::from_value(raw_val)?;
                    let policy = if allow_input {
                        CuaSafetyPolicy::AllowInput
                    } else {
                        CuaSafetyPolicy::DryRun
                    };
                    println!("{}", serde_json::to_string_pretty(&execute_cua_action(&act, policy)?)?);
                }
            } else {
                let caps = detect_capabilities();
                let brains = cua_brain_presets();
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "capabilities": caps,
                            "brain_presets": brains,
                        }))?
                    );
                } else {
                    print!(
                        "{}",
                        tui_theme::cli_header(
                            "PROM CUA",
                            &format!("{:?} · capture={} · input={}", caps.session, caps.can_capture, caps.can_inject_input)
                        )
                    );
                    print!(
                        "{}",
                        tui_theme::format_kv_card(
                            "CAPABILITIES",
                            &[
                                ("Session", format!("{:?}", caps.session)),
                                ("Capture", caps.capture_tool.unwrap_or_else(|| "none".into())),
                                ("Window", caps.window_tool.unwrap_or_else(|| "none".into())),
                                ("Input", caps.input_tool.unwrap_or_else(|| "none".into())),
                            ],
                            84,
                        )
                    );
                    for b in brains {
                        println!(
                            "  \x1b[1;36m{:<18}\x1b[0m \x1b[1;33m~{:>3}ms\x1b[0m  {:<24} \x1b[38;5;245m{}\x1b[0m",
                            b.name, b.approx_latency_ms, b.mode, b.model_id
                        );
                    }
                }
            }
        }
        Command::Argus {
            goal,
            watch,
            polls,
            interval_ms,
            voice,
            voice_secs,
            cue,
            daemon,
            overlay,
            cycles,
            speak,
            lane,
            tier,
            mode,
            max_steps,
            dry_run_cua,
            bench,
            json,
        } => {
            if bench {
                let route = route_request(
                    Lane::parse(&lane),
                    Tier::parse(&tier),
                    OnlineMode::parse(&mode),
                    detect_vram_mb(),
                    1,
                    false,
                );
                let mut ep = LlmEndpoint::from_route(&route, resolve_remote_api_key());
                if ep.reasoning_effort.is_none() {
                    ep.reasoning_effort = Some("none".into());
                }
                let _fg_lock = prom_core::FgLockGuard::enter("prom argus bench");
                let client = LlmClient::new()?;
                let _srv = ensure_live_server(&client, &route, "127.0.0.1", 8080, None).await?;
                let scenarios = prom_cua::argus_bench_scenarios();
                let mut cases = Vec::with_capacity(scenarios.len());
                for sc in &scenarios {
                    let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
                    rt.toolbox = prom_core::ToolboxKit::Cua;
                    rt.incognito = true;
                    rt.allow_remote_vision =
                        prom_core::OnlineMode::parse(&mode) != prom_core::OnlineMode::Offline;
                    let prompt_ctx = prom_cua::build_argus_prompt_context(&sc.observation, &sc.goal);
                    let mut msgs = vec![ChatMessage::text("system", prom_cua::argus_system_prompt())];
                    let t0 = std::time::Instant::now();
                    let res = rt
                        .run_chat_turn(&client, &ep, &mut msgs, &prompt_ctx, max_steps, false)
                        .await?;
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    cases.push(prom_cua::score_argus_bench_case(
                        sc,
                        res.steps,
                        &res.tool_trace,
                        &res.reply,
                        wall_ms,
                        res.stats.ttft_ms,
                        res.stats.tok_per_s,
                    ));
                }
                let total = cases.len().max(1);
                let passed = cases.iter().filter(|c| c.passed).count();
                let total_duplicates: usize = cases.iter().map(|c| c.duplicates).sum();
                let total_wasted_calls: usize = cases.iter().map(|c| c.wasted_calls).sum();
                let avg_wall_ms = cases.iter().map(|c| c.wall_ms).sum::<f64>() / total as f64;
                let avg_ttft_ms = cases.iter().map(|c| c.ttft_ms).sum::<f64>() / total as f64;
                let avg_tok_per_s = cases.iter().map(|c| c.tok_per_s).sum::<f64>() / total as f64;
                let report = prom_cua::ArgusBenchReport {
                    model: ep.model.clone(),
                    lane: lane.clone(),
                    tier: tier.clone(),
                    mode: mode.clone(),
                    passed,
                    total: cases.len(),
                    accuracy_pct: (passed as f64 * 100.0) / total as f64,
                    total_duplicates,
                    total_wasted_calls,
                    avg_wall_ms,
                    avg_ttft_ms,
                    avg_tok_per_s,
                    cases,
                };
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "Argus CUA Bench [model={}, lane={}, tier={}, mode={}]: {}/{} ({:.1}%) | dups={} waste={} | avg_wall={:.0}ms ttft={:.0}ms {:.1} tok/s",
                        report.model,
                        report.lane,
                        report.tier,
                        report.mode,
                        report.passed,
                        report.total,
                        report.accuracy_pct,
                        report.total_duplicates,
                        report.total_wasted_calls,
                        report.avg_wall_ms,
                        report.avg_ttft_ms,
                        report.avg_tok_per_s,
                    );
                    for c in &report.cases {
                        println!(
                            "  [{}] {:<20} steps={} dups={} waste={} {:>4.0}ms | {}",
                            if c.passed { "PASS" } else { "FAIL" },
                            c.id,
                            c.steps,
                            c.duplicates,
                            c.wasted_calls,
                            c.wall_ms,
                            c.fail_reason.as_deref().unwrap_or_else(|| c.reply.trim())
                        );
                    }
                }
                return Ok(());
            }
            let _overlay_guard = if overlay && prom_cua::overlay_supported() {
                match prom_cua::ArgusOverlayGuard::spawn() {
                    Ok(g) => Some(g),
                    Err(e) => {
                        eprintln!("[Argus] overlay skipped: {e}");
                        None
                    }
                }
            } else {
                None
            };

            if daemon {
                let _ = interval_ms;
                let whisper_worker = live_cmds::find_whisper_model()
                    .and_then(|m| live_cmds::WarmWhisperWorker::spawn(&m));
                let warm_tts = if speak {
                    tokio::task::spawn_blocking(prom_core::warmup_tts).await.unwrap_or(false)
                } else {
                    false
                };
                let route = route_request(
                    Lane::parse(&lane),
                    Tier::parse(&tier),
                    OnlineMode::parse(&mode),
                    detect_vram_mb(),
                    1,
                    false,
                );
                let mut ep = LlmEndpoint::from_route(&route, resolve_remote_api_key());
                if ep.reasoning_effort.is_none() {
                    ep.reasoning_effort = Some("none".into());
                }
                let _fg_lock = prom_core::FgLockGuard::enter("prom argus daemon");
                let client = LlmClient::new()?;
                let _srv = ensure_live_server(&client, &route, "127.0.0.1", 8080, None).await?;
                let policy = if dry_run_cua {
                    CuaSafetyPolicy::DryRun
                } else {
                    CuaSafetyPolicy::AllowInput
                };
                let _ = std::fs::remove_file(prom_cua::DEFAULT_ARGUS_EPISODES_PATH);
                let has_warm_whisper = whisper_worker.is_some();
                let (voice_stop, mut voice_rx) =
                    live_cmds::start_continuous_voice_listener(voice_secs, whisper_worker);
                eprintln!(
                    "[Argus Daemon] Ready (duplex=true, warm_whisper={has_warm_whisper}, warm_tts={warm_tts}, overlay={}, speak={speak}, policy={policy:?}). Speak anytime, queue next steps, or say 'stop'/'wait'/'stop argus'.",
                    _overlay_guard.is_some()
                );

                let init_obs = tokio::task::spawn_blocking(prom_cua::capture_argus_observation)
                    .await
                    .unwrap_or_else(|_| prom_cua::capture_argus_observation());
                prom_cua::emit_argus_cue(
                    &prom_cua::ArgusOverlayCue {
                        ts_ms: init_obs.ts_ms,
                        active: true,
                        mode: "listening".into(),
                        label: "Listening...".into(),
                        bounds: init_obs.active_window.as_ref().map(|w| [w.at[0], w.at[1], w.size[0], w.size[1]]),
                        cursor: init_obs.cursor,
                        action: None,
                    },
                    false,
                );

                let max_cycles = if cycles == 0 { usize::MAX } else { cycles };
                let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel::<usize>();
                let mut pending_goals: std::collections::VecDeque<String> =
                    std::collections::VecDeque::new();
                let mut active_job: Option<(usize, tokio::task::JoinHandle<()>)> = None;
                let mut next_cyc: usize = 0;
                let mut completed_cycles: usize = 0;

                let spawn_argus_goal = |cyc_id: usize,
                                        goal_txt: String,
                                        client_c: LlmClient,
                                        ep_c: LlmEndpoint,
                                        mode_c: String,
                                        done_tx_c: tokio::sync::mpsc::UnboundedSender<usize>|
                 -> tokio::task::JoinHandle<()> {
                    tokio::spawn(async move {
                        let cur_obs = tokio::task::spawn_blocking(prom_cua::capture_argus_observation)
                            .await
                            .unwrap_or_else(|_| prom_cua::capture_argus_observation());
                        let hint_bounds = prom_cua::resolve_target_bounds(&cur_obs, &goal_txt);
                        prom_cua::emit_argus_cue(
                            &prom_cua::ArgusOverlayCue {
                                ts_ms: cur_obs.ts_ms,
                                active: true,
                                mode: if dry_run_cua { "dry-run".into() } else { "acting".into() },
                                label: goal_txt.chars().take(80).collect(),
                                bounds: hint_bounds,
                                cursor: cur_obs.cursor,
                                action: Some("exec".into()),
                            },
                            !dry_run_cua,
                        );
                        let mut rt = AgentRuntime::new(policy);
                        rt.toolbox = prom_core::ToolboxKit::Cua;
                        rt.allow_remote_vision = prom_core::OnlineMode::parse(&mode_c) != prom_core::OnlineMode::Offline;
                        if let Some((fast_calls, fast_reply)) =
                            prom_cua::try_fast_argus_plan(&cur_obs, &goal_txt)
                        {
                            let mut fast_trace = Vec::new();
                            let mut fast_ok = true;
                            for (tool_name, args_val) in &fast_calls {
                                let args_s = args_val.to_string();
                                if !json {
                                    eprintln!("  [fast] {tool_name} {args_s}");
                                }
                                match rt.dispatch_tool(tool_name, &args_s).await {
                                    Ok(_) => fast_trace.push(format!("{tool_name} [ok]: {args_s}")),
                                    Err(e) => {
                                        fast_ok = false;
                                        fast_trace.push(format!("{tool_name} [err]: {args_s} ({e})"));
                                        break;
                                    }
                                }
                            }
                            if fast_ok {
                                println!("[Argus] {fast_reply}");
                                if speak && !dry_run_cua {
                                    let tts_msg = fast_reply.clone();
                                    tokio::task::spawn_blocking(move || {
                                        let _ = prom_core::speak_text(&tts_msg, None, true);
                                    });
                                }
                                prom_cua::append_argus_episode(
                                    std::path::Path::new(prom_cua::DEFAULT_ARGUS_EPISODES_PATH),
                                    &prom_cua::ArgusEpisode {
                                        ts_ms: prom_cua::osd::now_unix_ms(),
                                        active_window: cur_obs.active_window.as_ref().map(|w| w.class.clone()),
                                        active_tab: cur_obs.ui_snapshot.as_ref().map(|u| u.active_tab.clone()),
                                        goal: goal_txt,
                                        outcome: fast_reply,
                                        actions: fast_trace,
                                    },
                                );
                                let _ = done_tx_c.send(cyc_id);
                                return;
                            }
                        }
                        let prompt_ctx = prom_cua::build_argus_prompt_context(&cur_obs, &goal_txt);
                        let mut msgs = vec![ChatMessage::text("system", prom_cua::argus_system_prompt())];
                        match rt.run_chat_turn(&client_c, &ep_c, &mut msgs, &prompt_ctx, max_steps, !json).await {
                            Ok(res) => {
                                let reply_out = if !res.reply.trim().is_empty() {
                                    res.reply.trim().to_string()
                                } else if !res.tool_trace.is_empty() {
                                    res.tool_trace.join(" | ")
                                } else {
                                    format!("{} step(s)", res.steps)
                                };
                                println!("[Argus] {reply_out}");
                                if speak
                                    && !dry_run_cua
                                    && !res.tool_trace.iter().any(|t| t.starts_with("speak "))
                                    && let Some(tts_msg) = clean_reply_for_speech(&res.reply)
                                {
                                    // Non-blocking cancelable TTS playback so listener keeps running for instant barge-in.
                                    tokio::task::spawn_blocking(move || {
                                        let _ = prom_core::speak_text(&tts_msg, None, true);
                                    });
                                }
                                prom_cua::append_argus_episode(
                                    std::path::Path::new(prom_cua::DEFAULT_ARGUS_EPISODES_PATH),
                                    &prom_cua::ArgusEpisode {
                                        ts_ms: prom_cua::osd::now_unix_ms(),
                                        active_window: cur_obs.active_window.as_ref().map(|w| w.class.clone()),
                                        active_tab: cur_obs.ui_snapshot.as_ref().map(|u| u.active_tab.clone()),
                                        goal: goal_txt,
                                        outcome: reply_out.chars().take(160).collect(),
                                        actions: res.tool_trace.iter().take(4).cloned().collect(),
                                    },
                                );
                            }
                            Err(e) => eprintln!("[Argus Error] {e}"),
                        }
                        let _ = done_tx_c.send(cyc_id);
                    })
                };

                loop {
                    if active_job.is_none() {
                        if completed_cycles >= max_cycles {
                            break;
                        }
                        if let Some(next_goal) = pending_goals.pop_front() {
                            let cid = next_cyc;
                            next_cyc += 1;
                            let h = spawn_argus_goal(
                                cid,
                                next_goal,
                                client.clone(),
                                ep.clone(),
                                mode.clone(),
                                done_tx.clone(),
                            );
                            active_job = Some((cid, h));
                        }
                    }

                    tokio::select! {
                        ev_opt = voice_rx.recv() => {
                            let Some(ev) = ev_opt else { break };
                            let said = ev.text;
                            let utt_id = next_cyc;
                            println!("[Argus #{utt_id}] Heard: {said}");
                            match classify_voice_barge_in(&said) {
                                VoiceBargeAction::ExitDaemon => {
                                    prom_core::stop_speaking();
                                    if let Some((_, h)) = active_job.take() {
                                        h.abort();
                                    }
                                    pending_goals.clear();
                                    println!("[Argus Daemon] Stopping by voice command.");
                                    break;
                                }
                                VoiceBargeAction::StopAll => {
                                    prom_core::stop_speaking();
                                    if let Some((_, h)) = active_job.take() {
                                        h.abort();
                                    }
                                    pending_goals.clear();
                                    println!("[Argus] Interrupted.");
                                    prom_cua::emit_argus_cue(
                                        &prom_cua::ArgusOverlayCue {
                                            ts_ms: prom_cua::osd::now_unix_ms(),
                                            active: true,
                                            mode: "listening".into(),
                                            label: "Interrupted".into(),
                                            bounds: None,
                                            cursor: None,
                                            action: None,
                                        },
                                        false,
                                    );
                                }
                                VoiceBargeAction::InterruptAndSwitch => {
                                    prom_core::stop_speaking();
                                    if let Some((_, h)) = active_job.take() {
                                        h.abort();
                                    }
                                    pending_goals.clear();
                                    pending_goals.push_back(said);
                                }
                                VoiceBargeAction::ExecuteOrQueue => {
                                    if prom_core::is_speaking_now() && active_job.is_none() {
                                        prom_core::stop_speaking();
                                    }
                                    if active_job.is_some() {
                                        if pending_goals.len() < 6 {
                                            pending_goals.push_back(said.clone());
                                            println!("[Argus] Queued next ({}): {said}", pending_goals.len());
                                        }
                                    } else {
                                        pending_goals.push_back(said);
                                    }
                                }
                            }
                        }
                        done_id_opt = done_rx.recv() => {
                            if let Some(done_id) = done_id_opt
                                && active_job.as_ref().is_some_and(|(cid, _)| *cid == done_id)
                            {
                                active_job = None;
                                completed_cycles += 1;
                                if pending_goals.is_empty() {
                                    prom_cua::emit_argus_cue(
                                        &prom_cua::ArgusOverlayCue {
                                            ts_ms: prom_cua::osd::now_unix_ms(),
                                            active: true,
                                            mode: "listening".into(),
                                            label: "Listening...".into(),
                                            bounds: None,
                                            cursor: None,
                                            action: None,
                                        },
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
                voice_stop.store(true, std::sync::atomic::Ordering::Relaxed);
                prom_core::stop_speaking();
                if let Some((_, h)) = active_job.take() {
                    h.abort();
                }
                prom_cua::emit_argus_cue(
                    &prom_cua::ArgusOverlayCue {
                        ts_ms: prom_cua::osd::now_unix_ms(),
                        active: false,
                        mode: "idle".into(),
                        label: "Stopped".into(),
                        bounds: None,
                        cursor: None,
                        action: None,
                    },
                    false,
                );
            } else if watch {
                let _ = std::fs::remove_file(prom_cua::DEFAULT_ARGUS_EPISODES_PATH);
                let mut watcher = prom_cua::ArgusWatcher::new();
                let limit = if polls == 0 { usize::MAX } else { polls };
                let mut snapshots = Vec::new();
                for i in 0..limit {
                    let (obs, changed) = watcher.observe_step();
                    if changed || i == 0 {
                        if json {
                            snapshots.push(serde_json::json!({
                                "poll": i + 1,
                                "changed": changed,
                                "observation": obs,
                            }));
                        } else {
                            let ui_s = obs
                                .ui_snapshot
                                .as_ref()
                                .map(|u| format!("{}[{}]", u.surface, u.active_tab))
                                .unwrap_or_else(|| "ui:offline".into());
                            let win_s = obs
                                .active_window
                                .as_ref()
                                .map(|w| format!("{} ({})", w.class, w.title))
                                .unwrap_or_else(|| "none".into());
                            println!(
                                "[Argus #{:<3} changed={}] hash={:#x} {ui_s} | win={win_s}",
                                i + 1,
                                changed,
                                obs.state_hash
                            );
                        }
                    }
                    if i + 1 < limit {
                        std::thread::sleep(std::time::Duration::from_millis(interval_ms.max(50)));
                    }
                }
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "polls": watcher.polls,
                            "changes_seen": watcher.changes_seen,
                            "events": snapshots,
                        }))?
                    );
                }
            } else if let Some(target) = cue {
                let obs = prom_cua::capture_argus_observation();
                let bounds = prom_cua::resolve_target_bounds(&obs, &target);
                let cue_obj = prom_cua::ArgusOverlayCue {
                    ts_ms: obs.ts_ms,
                    active: true,
                    mode: "cue".into(),
                    label: format!("Target `{target}`"),
                    bounds,
                    cursor: obs.cursor,
                    action: None,
                };
                prom_cua::emit_argus_cue(&cue_obj, !dry_run_cua);
                if overlay && _overlay_guard.is_some() {
                    std::thread::sleep(std::time::Duration::from_millis(2500));
                }
                if json {
                    println!("{}", serde_json::to_string_pretty(&cue_obj)?);
                } else {
                    println!(
                        "Argus overlay cue emitted -> {} (target=`{target}`, bounds={bounds:?})",
                        prom_cua::DEFAULT_ARGUS_OVERLAY_PATH
                    );
                }
            } else {
                let eff_goal = if voice {
                    if !json {
                        eprintln!("[Argus] Listening ({voice_secs}s speech-band VAD)...");
                    }
                    let transcript = live_cmds::record_and_transcribe_voice(voice_secs).await?;
                    if !json {
                        eprintln!("[Argus] Heard: {transcript}");
                    }
                    Some(match goal {
                        Some(g) if !g.trim().is_empty() => format!("{g}\nVoice: {transcript}"),
                        _ => transcript,
                    })
                } else {
                    goal
                };

                let obs = prom_cua::capture_argus_observation();
                if let Some(goal_str) = eff_goal.filter(|g| !g.trim().is_empty()) {
                    prom_cua::emit_argus_cue(
                        &prom_cua::ArgusOverlayCue {
                            ts_ms: obs.ts_ms,
                            active: true,
                            mode: if dry_run_cua { "dry-run".into() } else { "acting".into() },
                            label: goal_str.chars().take(80).collect(),
                            bounds: None,
                            cursor: obs.cursor,
                            action: Some("plan".into()),
                        },
                        !dry_run_cua,
                    );
                    let prompt_ctx = prom_cua::build_argus_prompt_context(&obs, &goal_str);
                    let res = run_cli_agent_turn(
                        "prom argus",
                        &lane,
                        &tier,
                        &mode,
                        &prompt_ctx,
                        Some(prom_cua::argus_system_prompt()),
                        Some(prom_core::ToolboxKit::Cua),
                        max_steps,
                        dry_run_cua,
                        !json,
                    )
                    .await?;
                    prom_cua::emit_argus_cue(
                        &prom_cua::ArgusOverlayCue {
                            ts_ms: prom_cua::osd::now_unix_ms(),
                            active: false,
                            mode: "idle".into(),
                            label: "Done".into(),
                            bounds: None,
                            cursor: prom_cua::query_hyprland_cursor(),
                            action: None,
                        },
                        false,
                    );
                    prom_cua::append_argus_episode(
                        std::path::Path::new(prom_cua::DEFAULT_ARGUS_EPISODES_PATH),
                        &prom_cua::ArgusEpisode {
                            ts_ms: prom_cua::osd::now_unix_ms(),
                            active_window: obs.active_window.as_ref().map(|w| w.class.clone()),
                            active_tab: obs.ui_snapshot.as_ref().map(|u| u.active_tab.clone()),
                            goal: goal_str.chars().take(120).collect(),
                            outcome: if !res.reply.trim().is_empty() {
                                res.reply.chars().take(160).collect()
                            } else {
                                res.tool_trace.join(" | ").chars().take(160).collect()
                            },
                            actions: res.tool_trace.iter().take(4).cloned().collect(),
                        },
                    );
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "observation": obs,
                                "result": res,
                            }))?
                        );
                    } else if !res.reply.trim().is_empty() {
                        println!("{}", res.reply);
                    } else if !res.tool_trace.is_empty() {
                        println!("Argus completed actions: {}", res.tool_trace.join(" | "));
                    } else {
                        println!(
                            "Argus completed ({} steps, no text output; finish={:?}).",
                            res.steps, res.stats.finish_reason
                        );
                    }
                    if speak
                        && !dry_run_cua
                        && !res.tool_trace.iter().any(|t| t.starts_with("speak "))
                        && let Some(tts_msg) = clean_reply_for_speech(&res.reply)
                    {
                        let _ = tokio::task::spawn_blocking(move || {
                            prom_core::speak_text(&tts_msg, None, true)
                        })
                        .await;
                    }
                } else if json {
                    println!("{}", serde_json::to_string_pretty(&obs)?);
                } else {
                    print!(
                        "{}",
                        tui_theme::cli_header(
                            "PROM ARGUS",
                            &format!(
                                "hash={:#x} · {:?} · windows={}",
                                obs.state_hash,
                                obs.capabilities.session,
                                obs.windows.len()
                            )
                        )
                    );
                    let ui_str = obs
                        .ui_snapshot
                        .as_ref()
                        .map(|u| format!("{} ({} nodes, tab={})", u.surface, u.nodes.len(), u.active_tab))
                        .unwrap_or_else(|| format!("offline (socket={})", obs.ui_socket));
                    let win_str = obs
                        .active_window
                        .as_ref()
                        .map(|w| format!("{} — {}", w.class, w.title))
                        .unwrap_or_else(|| "none".into());
                    print!(
                        "{}",
                        tui_theme::format_kv_card(
                            "LIVE OBSERVATION",
                            &[
                                ("UI Socket", obs.ui_socket.clone()),
                                ("Prometheus UI", ui_str),
                                ("Active Window", win_str),
                                ("Cursor", format!("{:?}", obs.cursor)),
                                ("Capture/Input", format!("{:?} / {:?}", obs.capabilities.capture_tool, obs.capabilities.input_tool)),
                            ],
                            88,
                        )
                    );
                }
            }
        }
        Command::Voice { args } => {
            let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
            let rest = if args.len() > 1 { args[1..].join(" ") } else { String::new() };
            match sub {
                "status" => println!("{}", live_cmds::voice_status_summary()),
                "mic" => {
                    if rest.trim().is_empty() || rest.trim().eq_ignore_ascii_case("list") || rest.trim().eq_ignore_ascii_case("all") {
                        let (def, sources) = live_cmds::list_audio_sources();
                        let saved = live_cmds::load_saved_voice_source();
                        println!(
                            "{}",
                            live_cmds::format_audio_sources_summary(
                                &def,
                                saved.as_deref(),
                                &sources,
                                rest.trim().eq_ignore_ascii_case("all"),
                            )
                        );
                    } else if let Some(test_arg) = rest.trim().strip_prefix("test").map(str::trim).filter(|_| rest.trim().eq_ignore_ascii_case("test") || rest.trim().to_ascii_lowercase().starts_with("test ")) {
                        let secs = test_arg.parse::<u64>().unwrap_or(2);
                        println!("{}", live_cmds::probe_audio_source(secs).await?);
                    } else {
                        println!("{}", live_cmds::select_audio_source(&rest)?);
                    }
                }
                "lang" => {
                    if rest.trim().is_empty() {
                        println!("{}", live_cmds::voice_status_summary());
                    } else {
                        println!("{}", live_cmds::save_voice_lang(&rest)?);
                    }
                }
                "engine" => {
                    if rest.trim().is_empty() {
                        println!("{}", live_cmds::voice_status_summary());
                    } else {
                        println!("{}", live_cmds::save_voice_engine(&rest)?);
                    }
                }
                "setup" => {
                    let tier = if rest.trim().is_empty() { "turbo" } else { rest.trim() };
                    println!("{}", live_cmds::setup_whisper_model(tier).await?);
                }
                "record" => {
                    let secs = rest.trim().parse::<u64>().unwrap_or(15);
                    println!("{}", live_cmds::record_and_transcribe_voice(secs).await?);
                }
                other => {
                    if let Ok(secs) = other.parse::<u64>() {
                        println!("{}", live_cmds::record_and_transcribe_voice(secs).await?);
                    } else {
                        println!("Unknown `prom voice` subcommand `{other}`. Try: status | mic | mic test | lang <code|auto> | engine <auto|local|cloud> | setup [turbo|medium|small|base] | record [secs]");
                    }
                }
            }
        }
        Command::Agent {
            prompt,
            lane,
            tier,
            mode,
            max_steps,
            dry_run_cua,
            json,
            dry_run,
        } => {
            if dry_run {
                let route = route_request(
                    Lane::parse(&lane),
                    Tier::parse(&tier),
                    OnlineMode::parse(&mode),
                    detect_vram_mb(),
                    1,
                    false,
                );
                let ep = LlmEndpoint::from_route(&route, resolve_remote_api_key());
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "dry_run": true,
                        "endpoint": ep,
                        "route": route,
                        "tools": builtin_tool_schemas().len(),
                        "prompt": prompt,
                    }))?
                );
            } else {
                let res = run_cli_agent_turn(
                    "prom agent",
                    &lane,
                    &tier,
                    &mode,
                    &prompt,
                    None,
                    None,
                    max_steps,
                    dry_run_cua,
                    !json,
                )
                .await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("{}", res.reply);
                }
            }
        }
        Command::Live {
            lane,
            tier,
            mode,
            slots,
            host,
            port,
            max_steps,
            remote_model,
            worker_model,
            prompt,
            model,
            plain,
            dry_run_cua,
            no_osd,
            layout,
            resume,
        } => {
            let parsed_lane = Lane::parse(&lane);
            let parsed_tier = Tier::parse(&tier);
            let parsed_mode = OnlineMode::parse(&mode);
            let vram = detect_vram_mb();
            let route = route_request(parsed_lane, parsed_tier, parsed_mode, vram, slots, slots > 1);
            let api_key = resolve_remote_api_key();
            let cached_models = load_ranked_remote_models(&default_remote_cache_path());
            let local_url = format!("http://{host}:{port}/v1");

            let main_ep = if let Some(explicit) = remote_model {
                LlmEndpoint::remote_model(explicit, api_key.clone())
            } else if parsed_mode == OnlineMode::Online {
                if let Some(pref) = load_preferred_remote_model() {
                    LlmEndpoint::remote_model(pref, api_key.clone())
                } else if let Some(best) = pick_best_remote_model(&cached_models, parsed_lane, parsed_tier) {
                    LlmEndpoint::remote_model(best.id, api_key.clone())
                } else {
                    LlmEndpoint::from_route(&route, api_key.clone())
                }
            } else {
                let mut e = LlmEndpoint::from_route(&route, api_key.clone());
                if !route.is_remote
                    && std::env::var("GIN_LOCAL_URL")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .is_none()
                {
                    e.base_url = local_url.clone();
                }
                e
            };

            let worker_ep = if let Some(wm) = worker_model {
                LlmEndpoint::remote_model(wm, api_key.clone())
            } else if let Some(alt) = cached_models
                .iter()
                .find(|m| m.is_tee && m.id != main_ep.model)
            {
                LlmEndpoint::remote_model(alt.id.clone(), api_key.clone())
            } else if let Some(first) = cached_models.first() {
                LlmEndpoint::remote_model(first.id.clone(), api_key.clone())
            } else {
                main_ep.clone()
            };

            let client = LlmClient::new()?;
            let _managed = if !main_ep.is_remote {
                ensure_live_server(&client, &route, &host, port, model).await?
            } else {
                ManagedServer(None)
            };
            let policy = if dry_run_cua {
                CuaSafetyPolicy::DryRun
            } else {
                CuaSafetyPolicy::AllowInput
            };

            if let Some(p) = prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let mut rt = AgentRuntime::new(policy);
                let mut msgs = vec![ChatMessage::text(
                    "system",
                    AgentRuntime::default_system_prompt(),
                )];
                let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();
                let printer = tokio::spawn(async move {
                    let mut out = std::io::stdout();
                    while let Some(ev) = ev_rx.recv().await {
                        match ev {
                            AgentEvent::Token(t) => {
                                let _ = out.write_all(t.as_bytes());
                                let _ = out.flush();
                            }
                            AgentEvent::ToolStart { name, args } => {
                                eprintln!("\n  [tool] {name} {args}");
                            }
                            _ => {}
                        }
                    }
                    let _ = out.write_all(b"\n");
                    let _ = out.flush();
                });
                let res = rt
                    .run_chat_turn_stream(
                        &client,
                        &main_ep,
                        &mut msgs,
                        p,
                        max_steps,
                        false,
                        Some(&ev_tx),
                        None,
                    )
                    .await?;
                drop(ev_tx);
                let _ = printer.await;
                eprintln!(
                    "[prom live] {} [{}] | {:.2}s | {:.1} tok/s | TTFT {:.0}ms",
                    main_ep.model,
                    main_ep.privacy_badge(),
                    res.stats.elapsed_ms / 1000.0,
                    res.stats.tok_per_s,
                    res.stats.ttft_ms
                );
                return Ok(());
            }

            if !plain && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                live_tui::run_live_tui(
                    live_tui::LiveTuiConfig {
                        lane: parsed_lane,
                        tier: parsed_tier,
                        mode: parsed_mode,
                        local_base_url: local_url,
                        main_endpoint: main_ep,
                        worker_endpoint: worker_ep,
                        api_key,
                        max_steps,
                        cua_policy: policy,
                        osd_enabled: !no_osd,
                        initial_layout: live_tui::LayoutMode::parse(&layout),
                        resume_id: resume,
                    },
                    client,
                )
                .await?;
                return Ok(());
            }

            let mut rt = AgentRuntime::new(policy);
            let mut msgs = vec![ChatMessage::text(
                "system",
                AgentRuntime::default_system_prompt(),
            )];
            println!(
                "Prometheus Live (plain) — main: {} [{}] | worker: {} [{}] | CUA: {:?}\nCommands: /windows, /view <glb> [shader], /cua <on|dry>, /clear, /quit",
                main_ep.model,
                main_ep.privacy_badge(),
                worker_ep.model,
                worker_ep.privacy_badge(),
                rt.cua_policy
            );
            let stdin = std::io::stdin();
            let mut lines = stdin.lock().lines();
            loop {
                print!("\nprom({})> ", parsed_lane.as_str());
                let _ = std::io::stdout().flush();
                let Some(line_res) = lines.next() else {
                    break;
                };
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match trimmed {
                    "/quit" | "/exit" | "exit" | "quit" => break,
                    "/help" => {
                        println!(
                            "  /windows            List open Hyprland windows\n  /view <glb> [sh]    Pop out non-blocking 3D viewer window\n  /cua <on|dry>       Toggle live desktop CUA input\n  /clear              Reset conversation context\n  /quit               Exit live session"
                        );
                        continue;
                    }
                    "/clear" => {
                        msgs.truncate(1);
                        println!("[cleared conversation]");
                        continue;
                    }
                    "/windows" => {
                        let w = prom_cua::query_hyprland_windows()
                            .unwrap_or_else(|e| serde_json::json!({ "error": e.to_string() }));
                        println!("{}", serde_json::to_string_pretty(&w)?);
                        continue;
                    }
                    _ if trimmed.starts_with("/cua ") => {
                        let arg = trimmed.strip_prefix("/cua ").unwrap_or("").trim();
                        rt.cua_policy = if arg == "dry" || arg == "off" {
                            CuaSafetyPolicy::DryRun
                        } else {
                            CuaSafetyPolicy::AllowInput
                        };
                        println!("[CUA policy -> {:?}]", rt.cua_policy);
                        continue;
                    }
                    _ if trimmed.starts_with("/view ") => {
                        let rest: Vec<&str> = trimmed.split_whitespace().collect();
                        if let Some(p) = rest.get(1) {
                            let glb_p = rt.vars.expand(p);
                            let sh = rest.get(2).copied().unwrap_or("default");
                            let exe = std::env::current_exe()
                                .map(|e| e.display().to_string())
                                .unwrap_or_else(|_| "prom".to_string());
                            match spawn_detached_terminal(
                                &format!("Prometheus 3D — {glb_p}"),
                                &[exe, "view".into(), glb_p, "--shader".into(), sh.into()],
                            ) {
                                Ok(via) => println!("[viewer spawned via {via}]"),
                                Err(e) => eprintln!("[viewer error] {e}"),
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
                let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();
                let printer = tokio::spawn(async move {
                    let mut out = std::io::stdout();
                    while let Some(ev) = ev_rx.recv().await {
                        if let AgentEvent::Token(t) = ev {
                            let _ = out.write_all(t.as_bytes());
                            let _ = out.flush();
                        }
                    }
                    let _ = out.write_all(b"\n");
                    let _ = out.flush();
                });
                match rt
                    .run_chat_turn_stream(
                        &client,
                        &main_ep,
                        &mut msgs,
                        trimmed,
                        max_steps,
                        true,
                        Some(&ev_tx),
                        None,
                    )
                    .await
                {
                    Ok(res) => {
                        drop(ev_tx);
                        let _ = printer.await;
                        eprintln!(
                            "  [{:.2}s · {:.1} tok/s]",
                            res.stats.elapsed_ms / 1000.0,
                            res.stats.tok_per_s
                        );
                    }
                    Err(e) => {
                        drop(ev_tx);
                        let _ = printer.await;
                        eprintln!("[error] {e}");
                    }
                }
            }
        }
        Command::Serve {
            lane,
            tier,
            slots,
            host,
            port,
            model,
            bin,
            dry_run,
        } => {
            let parsed_lane = Lane::parse(&lane);
            let parsed_tier = Tier::parse(&tier);
            let vram = detect_vram_mb();
            let route = route_request(
                parsed_lane,
                parsed_tier,
                OnlineMode::Offline,
                vram,
                slots,
                slots > 1,
            );
            let discovered = resolve_local_gguf(parsed_lane, parsed_tier, model);
            let cache_dir = default_kv_cache_dir();
            if !dry_run && let Some(dir) = &cache_dir {
                let _ = std::fs::create_dir_all(dir);
            }
            let (cmd_bin, args, envs) = build_llama_server_launch(
                &route,
                &host,
                port,
                discovered.as_deref(),
                cache_dir.as_deref(),
                bin.as_deref(),
            );
            if dry_run {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "dry_run": true,
                        "bin": cmd_bin.display().to_string(),
                        "env": envs,
                        "args": args,
                        "local_gguf": discovered.map(|p| p.display().to_string()),
                        "endpoint": format!("http://{host}:{port}/v1"),
                        "route": route,
                    }))?
                );
            } else {
                eprintln!(
                    "[prom serve] starting {} -> http://{host}:{port}/v1 ({})",
                    cmd_bin.display(),
                    route.model.id
                );
                let mut cmd = std::process::Command::new(&cmd_bin);
                cmd.args(&args);
                for (k, v) in envs {
                    cmd.env(k, v);
                }
                let status = cmd.status()?;
                if !status.success() {
                    bail!("llama-server exited with status {status}");
                }
            }
        }
        Command::Vault { action, passphrase } => {
            let arg = match passphrase {
                Some(p) if !p.trim().is_empty() => format!("{action} {p}"),
                _ => action,
            };
            println!("{}", live_cmds::run_vault_cmd(&arg));
        }
        Command::Consolidate { dry_run, local_url } => {
            let client = LlmClient::new()?;
            let cwd = std::env::current_dir()?;
            let model = prom_core::route_request(
                Lane::Coding,
                Tier::Caveman,
                OnlineMode::Offline,
                0,
                1,
                false,
            )
            .model
            .id;
            let report = client
                .consolidate_local(
                    &local_url,
                    &model,
                    &cwd,
                    &prom_core::default_memory_db_path(),
                    &prom_core::default_traces_db_path(),
                    dry_run,
                )
                .await?;
            println!("{}", report.format_summary());
        }
        Command::HeartbeatDaemon { goal, interval, max_ticks } => {
            run_heartbeat_daemon(&goal, interval.clamp(5, 3600), max_ticks).await?;
        }
        Command::BenchHarness { json } => {
            let cwd = std::env::current_dir()?;
            println!("{}", live_cmds::run_harness_benchmark(&cwd, json));
        }
        Command::BenchModels {
            models,
            mode,
            tasks,
            dataset,
            limit,
            max_steps,
            local_url,
            add_baseline,
            report,
            baselines,
            json,
        } => {
            if let Some(spec) = add_baseline {
                match live_cmds::parse_and_save_external_baseline(&spec) {
                    Ok(msg) => println!("{msg}"),
                    Err(err) => anyhow::bail!("{err}"),
                }
                if !report && !baselines && models.trim().is_empty() {
                    return Ok(());
                }
            }
            if report || baselines {
                let bl = prom_core::load_external_baselines(&prom_core::default_external_baselines_path());
                let runs = if baselines {
                    Vec::new()
                } else {
                    prom_core::load_model_evals(&prom_core::default_model_evals_path(), 30)
                };
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "runs": runs,
                            "external_baselines": bl
                        }))?
                    );
                } else {
                    println!("{}", prom_core::format_eval_comparison_table(&runs, &bl));
                }
                return Ok(());
            }

            let api_key = resolve_remote_api_key();
            let raw_specs: Vec<String> = if models.trim().is_empty() {
                let mut v = vec!["local".to_string()];
                if api_key.is_some() {
                    v.push("TEE/qwen4-35b-a3b-uncensored".to_string());
                }
                v
            } else {
                models
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            };
            let endpoints: Vec<LlmEndpoint> = raw_specs
                .into_iter()
                .map(|m| {
                    if m.eq_ignore_ascii_case("local") {
                        LlmEndpoint::local(local_url.clone(), "local")
                    } else if m.contains('/') {
                        LlmEndpoint::remote_model(m, api_key.clone())
                    } else {
                        LlmEndpoint::local(local_url.clone(), m)
                    }
                })
                .collect();

            let client = LlmClient::new()?;
            let runs = if let Some(ds_path) = dataset {
                let ext_tasks = prom_agent::load_external_task_jsonl(&ds_path, limit)?;
                prom_agent::run_external_eval_suite(
                    &client,
                    &endpoints,
                    prom_core::EvalMode::parse(&mode),
                    &ext_tasks,
                    max_steps,
                )
                .await?
            } else {
                prom_agent::run_model_eval_suite(
                    &client,
                    &endpoints,
                    prom_core::EvalMode::parse(&mode),
                    prom_agent::EvalTaskFilter::parse(&tasks),
                    max_steps,
                )
                .await?
            };
            let bl = prom_core::load_external_baselines(&prom_core::default_external_baselines_path());
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "runs": runs,
                        "external_baselines": bl
                    }))?
                );
            } else {
                println!("{}", prom_core::format_eval_comparison_table(&runs, &bl));
            }
        }
        Command::InferProbe { gguf, json } => {
            let engine = prom_infer::InferGpuEngine::new()?;
            let parity = engine.run_parity_bench()?;
            let gguf_info = gguf
                .as_ref()
                .map(|p| prom_infer::GgufTensorIndex::open(p))
                .transpose()?;
            let moe_report = if let Some(ref g) = gguf_info {
                let mc = prom_infer::MoeHybridConfig::from_gguf(g);
                let moe_layer = (0..g.n_layers)
                    .find(|&i| g.by_name.contains_key(&format!("blk.{i}.ffn_gate_inp.weight")))
                    .unwrap_or(0);
                if mc.n_experts > 0 && mc.emb_dim > 0 && g.by_name.contains_key(&format!("blk.{moe_layer}.ffn_gate_inp.weight")) {
                    let x_probe: Vec<f32> = (0..mc.emb_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.02).collect();
                    Some(prom_infer::probe_moe_layer_live(g, Some(&engine), moe_layer, &x_probe)?)
                } else {
                    None
                }
            } else {
                None
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "gpu_parity": parity,
                        "gguf": gguf_info.as_ref().map(|g| serde_json::json!({
                            "arch": g.arch,
                            "n_layers": g.n_layers,
                            "shards": g.shards.len(),
                            "tensors": g.tensors.len(),
                        })),
                        "moe_hybrid": moe_report,
                    }))?
                );
            } else {
                println!(
                    "prom-infer [{} | {} | {}]: parity_ok={} | f32_err={:.2e} ({:.2}ms) | q8_err={:.2e} ({:.2}ms vs cpu {:.2}ms) | q4k_err={:.2e} ({:.2}ms) | q6k_err={:.2e} ({:.2}ms)",
                    parity.backend,
                    parity.adapter_name,
                    engine.limits_summary(),
                    parity.parity_ok,
                    parity.f32_max_abs_err,
                    parity.f32_gpu_ms,
                    parity.q8_max_abs_err,
                    parity.q8_gpu_ms,
                    parity.q8_cpu_ms,
                    parity.q4k_max_abs_err,
                    parity.q4k_gpu_ms,
                    parity.q6k_max_abs_err,
                    parity.q6k_gpu_ms
                );
                if let Some(g) = gguf_info {
                    println!(
                        "GGUF Index: arch={} | layers={} | shards={} | tensors={}",
                        g.arch,
                        g.n_layers,
                        g.shards.len(),
                        g.tensors.len()
                    );
                }
                if let Some(m) = moe_report {
                    println!(
                        "MoE Layer {} [{} | top-{}/{} | quant={}/{} | shared={} | gpu={}]: active={:.2} MB / full={:.2} MB | time={:.2}ms | L2={:.4} | experts={:?}",
                        m.layer_idx,
                        m.cfg.arch,
                        m.cfg.n_used,
                        m.cfg.n_experts,
                        m.expert_gate_type,
                        m.expert_down_type,
                        m.has_shared_expert,
                        m.gpu_executed,
                        m.active_bytes_mb,
                        m.full_layer_exps_mb,
                        m.latency_ms,
                        m.output_l2,
                        m.routed_experts
                    );
                }
            }
        }
        Command::InferRun { gguf, mmproj, images, prompt, max_tokens, cpu, json } => {
            let model = prom_infer::LoadedModel::load_with_mmproj(&gguf, mmproj.as_deref(), !cpu)?;
            let res = if images.is_empty() {
                model.generate_greedy(&prompt, max_tokens)?
            } else {
                let img_srcs: Vec<String> = images.iter().map(|p| p.display().to_string()).collect();
                let chat_prompt = if prompt.contains("<|im_start|>") {
                    prompt.clone()
                } else {
                    let tags: String = (0..img_srcs.len()).map(|_| "<prom_image>").collect();
                    format!("<|im_start|>user\n{tags}{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>\n")
                };
                let mut no_cache = Vec::new();
                model.generate_stream_multimodal(
                    &chat_prompt,
                    &img_srcs,
                    max_tokens,
                    &prom_infer::SamplingConfig::default(),
                    &mut no_cache,
                    |_| true,
                )?
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "prom-infer [{} | {}]: prompt={}t gen={}t | prefill={:.1}ms | decode={:.1}ms ({:.2} tok/s)\n> {}{}",
                    res.backend,
                    res.adapter_name,
                    res.prompt_tokens,
                    res.generated_tokens,
                    res.prefill_ms,
                    res.decode_ms,
                    res.decode_tok_per_s,
                    prompt,
                    res.text
                );
            }
        }
        Command::InferServe { gguf, mmproj, bind, name, cpu, no_think } => {
            let model = std::sync::Arc::new(prom_infer::LoadedModel::load_with_mmproj(&gguf, mmproj.as_deref(), !cpu)?);
            if !cpu && std::env::var("PROM_NO_PREWARM").is_err() {
                let _ = model.prewarm();
            }
            let cached = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            prom_infer::serve_openai_http_with_opts(model, cached, &bind, &name, no_think)?;
        }
        Command::HillClimb {
            goal,
            score_cmd,
            dir,
            iters,
            max_steps,
            local_url,
            model,
            log,
            json,
        } => {
            let cwd = std::env::current_dir()?;
            let client = prom_agent::LlmClient::new()?;
            let ep = prom_agent::LlmEndpoint::local(local_url, model);
            let cfg = prom_agent::HillClimbConfig {
                goal,
                score_cmd,
                direction: prom_agent::OptimizeDirection::parse(&dir),
                iterations: iters,
                max_steps_per_iter: max_steps,
                toolbox: prom_core::ToolboxKit::Tree,
            };
            let rep = prom_agent::run_hill_climb(&client, &ep, &cwd, &cfg, log.as_deref()).await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "HillClimb ({:?}): baseline={:.4} best={:.4} kept={} reverted={} tokens={} elapsed={}ms",
                    rep.direction, rep.baseline_score, rep.best_score, rep.kept_count, rep.reverted_count, rep.total_tokens, rep.total_ms
                );
                for s in &rep.curve {
                    println!(
                        "  iter {:>2}: {} score={} best={:.4} ({})",
                        s.iteration,
                        if s.kept { "KEPT    " } else { "REVERTED" },
                        s.score.map(|v| format!("{v:.4}")).unwrap_or_else(|| "err".into()),
                        s.best_score,
                        s.note
                    );
                }
            }
        }
        Command::Stone { args, json } => {
            let has_json = json || args.iter().any(|a| a == "--json");
            let filtered: Vec<&str> = args.iter().filter(|a| a.as_str() != "--json").map(String::as_str).collect();
            let joined = filtered.join(" ");
            let tr = joined.trim();
            if has_json && (tr.is_empty() || tr == "status") {
                let st = prom_core::stone_status(&prom_core::default_altar_path(), &prom_core::default_gain_path());
                println!("{}", serde_json::to_string_pretty(&st)?);
            } else if has_json && (tr == "queue" || tr == "list" || tr == "altar") {
                let ledger = prom_core::load_altar(&prom_core::default_altar_path());
                println!("{}", serde_json::to_string_pretty(&ledger)?);
            } else if has_json && tr == "verdicts" {
                let vs = prom_core::load_verdict_stats(&prom_core::default_verdicts_path());
                println!("{}", serde_json::to_string_pretty(&vs)?);
            } else if has_json && let Some(rest_fit) = tr.strip_prefix("fit") {
                let mut parts = rest_fit.split_whitespace();
                let params_b = parts.next().and_then(|s| s.trim_end_matches(['b', 'B']).parse::<f64>().ok()).unwrap_or(7.0);
                let ctx = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(8192);
                let rec = prom_core::recommend_gguf_fit(params_b, detect_vram_mb(), prom_core::detect_system_ram_mb(), ctx);
                println!("{}", serde_json::to_string_pretty(&rec)?);
            } else if has_json && let Some(q) = tr.strip_prefix("search ") {
                let hits = prom_core::stone_search(q.trim(), 15);
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else {
                println!("{}", live_cmds::run_stone_cmd(&joined));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceBargeAction {
    ExitDaemon,
    StopAll,
    InterruptAndSwitch,
    ExecuteOrQueue,
}

/// Classify a decoded voice phrase for duplex barge-in vs queued execution.
fn classify_voice_barge_in(said: &str) -> VoiceBargeAction {
    let low = said
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(['.', '!', '?', ','])
        .to_string();
    if low.contains("stop argus") || low.contains("quit argus") || low.contains("exit argus") {
        return VoiceBargeAction::ExitDaemon;
    }
    if matches!(
        low.as_str(),
        "stop" | "cancel" | "abort" | "quiet" | "shut up" | "be quiet" | "never mind" | "arrête" | "arrete" | "ta gueule"
    ) {
        return VoiceBargeAction::StopAll;
    }
    if low == "no"
        || ["wait", "no,", "no ", "not that", "wrong", "actually", "instead", "hold on", "skip"]
            .iter()
            .any(|p| low.starts_with(p))
    {
        return VoiceBargeAction::InterruptAndSwitch;
    }
    VoiceBargeAction::ExecuteOrQueue
}

/// Filter Argus replies before speaking so TTS never reads raw tool JSON or `[Completed ...]` traces aloud.
fn clean_reply_for_speech(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.contains("{\"action\"")
        || trimmed.contains("{\"op\"")
        || trimmed.contains("cua_act")
        || trimmed.contains("cua_inspect")
        || trimmed.contains("bg_cmd")
    {
        return None;
    }
    let clean: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    (clean.chars().count() >= 4).then_some(clean)
}

#[allow(clippy::too_many_arguments)]
async fn run_cli_agent_turn(
    lock_tag: &str,
    lane: &str,
    tier: &str,
    mode: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    toolbox: Option<prom_core::ToolboxKit>,
    max_steps: usize,
    dry_run_cua: bool,
    stream_stdout: bool,
) -> Result<prom_agent::AgentTurnResult> {
    let route = route_request(
        Lane::parse(lane),
        Tier::parse(tier),
        OnlineMode::parse(mode),
        detect_vram_mb(),
        1,
        false,
    );
    let mut ep = LlmEndpoint::from_route(&route, resolve_remote_api_key());
    if toolbox == Some(prom_core::ToolboxKit::Cua) && ep.reasoning_effort.is_none() {
        ep.reasoning_effort = Some("none".into());
    }
    let _fg_lock = prom_core::FgLockGuard::enter(lock_tag);
    let client = LlmClient::new()?;
    let _srv = ensure_live_server(&client, &route, "127.0.0.1", 8080, None).await?;
    let policy = if dry_run_cua {
        CuaSafetyPolicy::DryRun
    } else {
        CuaSafetyPolicy::AllowInput
    };
    let mut rt = AgentRuntime::new(policy);
    if let Some(kit) = toolbox {
        rt.toolbox = kit;
    }
    rt.allow_remote_vision = prom_core::OnlineMode::parse(mode) != prom_core::OnlineMode::Offline;
    let sys = system_prompt.unwrap_or_else(|| AgentRuntime::default_system_prompt());
    let mut msgs = vec![ChatMessage::text("system", sys)];
    rt.run_chat_turn(&client, &ep, &mut msgs, prompt, max_steps, stream_stdout)
        .await
}

async fn run_heartbeat_daemon(goal: &str, interval_secs: u64, max_ticks: usize) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let data_dir = prom_core::default_data_dir();
    struct HeartbeatPidGuard(std::path::PathBuf);
    impl Drop for HeartbeatPidGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let pid_file = data_dir.join("heartbeat.pid");
    let _ = prom_core::atomic_write_bytes_with_mode(
        &pid_file,
        std::process::id().to_string().as_bytes(),
        Some(0o600),
    );
    let _pid_guard = HeartbeatPidGuard(pid_file.clone());

    let client = LlmClient::new()?;
    let api_key = resolve_remote_api_key();
    let mut tick = 0usize;
    loop {
        if !pid_file.is_file() {
            println!("[{}] heartbeat stopped cleanly (PID file removed).", prom_core::unix_now_secs());
            break;
        }
        tick += 1;
        if !prom_core::try_acquire_fg_lock("prom heartbeat") {
            println!("[{}] tick {tick}: foreground GPU busy -> yielding", prom_core::unix_now_secs());
        } else {
            let _lock = prom_core::FgLockGuard { acquired: true };
            let mode = if api_key.is_some() { OnlineMode::Online } else { OnlineMode::Offline };
            let route = route_request(Lane::Coding, Tier::Caveman, mode, detect_vram_mb(), 1, false);
            let ep = LlmEndpoint::from_route(&route, api_key.clone());
            let state_hint = std::fs::read_to_string(cwd.join(".prometheus/state.md"))
                .unwrap_or_else(|_| "(no .prometheus/state.md yet)".into());
            let prompt = format!(
                "[Heartbeat Tick {tick}] Goal: {goal}\nState snapshot:\n{}\nTake one focused verification/progress action. If the goal is fully complete, end with [HEARTBEAT_DONE].",
                state_hint.chars().take(1200).collect::<String>()
            );
            let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
            let mut msgs = vec![ChatMessage::text("system", rt.build_immutable_system_prompt("chat"))];
            match rt.run_chat_turn(&client, &ep, &mut msgs, &prompt, 4, false).await {
                Ok(res) => {
                    let snippet: String = res.reply.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect();
                    println!("[{}] tick {tick} ok ({:.1}s): {snippet}", prom_core::unix_now_secs(), res.stats.elapsed_ms / 1000.0);
                    let _ = prom_core::write_state_md(
                        &cwd,
                        goal,
                        if res.reply.contains("[HEARTBEAT_DONE]") { "done" } else { "running" },
                        &[],
                        &res.files_modified,
                    );
                    if res.reply.contains("[HEARTBEAT_DONE]") {
                        println!("[{}] heartbeat goal marked [HEARTBEAT_DONE] -> exiting.", prom_core::unix_now_secs());
                        break;
                    }
                }
                Err(e) => {
                    println!("[{}] tick {tick} deferred: {e}", prom_core::unix_now_secs());
                }
            }
        }
        if max_ticks > 0 && tick >= max_ticks {
            break;
        }
        tokio::time::sleep(Duration::from_secs(interval_secs)).await;
    }
    let _ = std::fs::remove_file(&pid_file);
    Ok(())
}

#[cfg(test)]
mod argus_duplex_tests {
    use super::*;

    #[test]
    fn classify_voice_barge_in_handles_exit_stop_interrupt_and_queue() {
        assert_eq!(classify_voice_barge_in("Stop Argus."), VoiceBargeAction::ExitDaemon);
        assert_eq!(classify_voice_barge_in("stop!"), VoiceBargeAction::StopAll);
        assert_eq!(classify_voice_barge_in("quiet"), VoiceBargeAction::StopAll);
        assert_eq!(
            classify_voice_barge_in("No, switch to Firefox"),
            VoiceBargeAction::InterruptAndSwitch
        );
        assert_eq!(
            classify_voice_barge_in("Actually full screen it"),
            VoiceBargeAction::InterruptAndSwitch
        );
        assert_eq!(
            classify_voice_barge_in("Open my password manager"),
            VoiceBargeAction::ExecuteOrQueue
        );
    }
}
