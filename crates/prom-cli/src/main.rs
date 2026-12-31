//! `prom`: high-speed Rust CLI for Prometheus 3D inspection, terrain gen, scene composition & async tasks.

use std::path::PathBuf;
use std::time::Instant;

mod viewer;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::pose::{evaluate_pose_with_clip, load_clips};
use prom_3d::{ActorPlacement, audit_world_glb, compose_scene_glb, emit_kitty_rgb, generate_world_glb, parse_glb};
use prom_agent::{AgentRuntime, LlmClient, LlmEndpoint, builtin_tool_schemas};
use prom_core::{
    BackgroundTaskManager, ConvVars, Lane, OnlineMode, Tier, build_llama_server_launch,
    default_kv_cache_dir, default_model_roots, detect_vram_mb, linkify_paths,
    organize_model_symlinks, plan_swarm_mix, route_request, scan_local_models,
};
use prom_cua::{
    CuaAction, CuaSafetyPolicy, cua_brain_presets, detect_capabilities, draw_som_grid,
    execute_cua_action,
};
use prom_render::{HeadlessRenderer, RenderOptions, builtin_shaders};

#[derive(Parser)]
#[command(name = "prom", about = "Prometheus-RS 3D & Orchestration CLI", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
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
    },
    /// Scan local GGUFs + stale partials across ~/models, HF hub, and Ollama; optionally create organized symlinks.
    Models {
        #[arg(long)]
        organize: Option<PathBuf>,
    },
    /// Inspect desktop Computer-Use capabilities, Dory/VLM brain presets, or dry-run an action / SoM grid.
    Cua {
        #[arg(long)]
        action: Option<String>,
        #[arg(long)]
        grid_test: Option<PathBuf>,
        #[arg(long)]
        allow_input: bool,
    },
    /// Run a native Rust OpenAI-compatible agent turn (or print routed config with --dry-run).
    Agent {
        prompt: String,
        #[arg(long, default_value = "dory")]
        lane: String,
        #[arg(long, default_value = "caveman")]
        tier: String,
        #[arg(long, default_value = "offline")]
        mode: String,
        #[arg(long, default_value_t = 6)]
        max_steps: usize,
        #[arg(long)]
        dry_run: bool,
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
    match cli.cmd {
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
        Command::Route {
            lane,
            tier,
            mode,
            slots,
            swarm,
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
            println!("{}", serde_json::to_string_pretty(&dec)?);
        }
        Command::SwarmPlan {
            objective,
            lanes,
            mode,
            workers,
        } => {
            let vram = detect_vram_mb();
            let parsed_lanes: Vec<Lane> = lanes
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(Lane::parse)
                .collect();
            let plan = plan_swarm_mix(&objective, &parsed_lanes, OnlineMode::parse(&mode), vram, workers);
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        Command::Models { organize } => {
            let inv = scan_local_models(&default_model_roots());
            let links = if let Some(dir) = &organize {
                Some(organize_model_symlinks(&inv, dir)?)
            } else {
                None
            };
            let out = serde_json::json!({
                "inventory": inv,
                "organized_links": links,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Cua {
            action,
            grid_test,
            allow_input,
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
            } else if let Some(act_raw) = action {
                let act: CuaAction = serde_json::from_str(&act_raw)?;
                let policy = if allow_input {
                    CuaSafetyPolicy::AllowInput
                } else {
                    CuaSafetyPolicy::DryRun
                };
                println!("{}", serde_json::to_string_pretty(&execute_cua_action(&act, policy)?)?);
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "capabilities": detect_capabilities(),
                        "brain_presets": cua_brain_presets(),
                    }))?
                );
            }
        }
        Command::Agent {
            prompt,
            lane,
            tier,
            mode,
            max_steps,
            dry_run,
        } => {
            let vram = detect_vram_mb();
            let route = route_request(
                Lane::parse(&lane),
                Tier::parse(&tier),
                OnlineMode::parse(&mode),
                vram,
                1,
                false,
            );
            let api_key = std::env::var("GIN_REMOTE_API_KEY")
                .or_else(|_| std::env::var("NANOGPT_API_KEY"))
                .ok();
            let ep = LlmEndpoint::from_route(&route, api_key);
            if dry_run {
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
                let client = LlmClient::new()?;
                let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
                let res = rt.run_turn(&client, &ep, &prompt, max_steps).await?;
                println!("{}", serde_json::to_string_pretty(&res)?);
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
            let discovered = if model.is_some() {
                model
            } else {
                let inv = scan_local_models(&default_model_roots());
                let want_role = parsed_lane.as_str();
                inv.models
                    .into_iter()
                    .find(|m| {
                        let mrole = m.role.to_ascii_lowercase();
                        let mname = m.name.to_ascii_lowercase();
                        match parsed_lane {
                            Lane::Dory => mrole == "dory",
                            Lane::DoryUncensored => mrole == "dory-uncensored",
                            Lane::Coding | Lane::Cyber | Lane::Finance => {
                                mrole == want_role
                                    || (parsed_tier == Tier::Xl && mname.contains("qwen3-30b"))
                                    || (parsed_tier != Tier::Xl && mname.contains("qwen"))
                            }
                            Lane::Uncensored => mrole == "uncensored",
                            Lane::Tee => false,
                        }
                    })
                    .map(|m| PathBuf::from(m.path))
            };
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
    }
    Ok(())
}
