//! Interactive flicker-free Kitty + Vulkan live 3D GLB viewer (`prom view`).

use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use glam::Vec3;
use prom_3d::glb::GlbDoc;
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::pose::load_clips;
use prom_3d::{emit_kitty_rgb, parse_glb};
use prom_render::{Camera, HeadlessRenderer, RenderOptions, builtin_shaders};

pub struct ViewerConfig {
    pub width: u32,
    pub height: u32,
    pub initial_shader: String,
    pub cols: u16,
    pub rows: u16,
    pub max_frames: Option<usize>,
    pub headless: bool,
}

struct TermRawGuard {
    fd: i32,
    orig: libc::termios,
    orig_flags: i32,
    active: bool,
}

impl TermRawGuard {
    fn enter() -> Self {
        let fd = libc::STDIN_FILENO;
        if !std::io::stdin().is_terminal() {
            return Self {
                fd,
                // SAFETY: zeroed termios is ignored when active == false.
                orig: unsafe { std::mem::zeroed() },
                orig_flags: 0,
                active: false,
            };
        }
        // SAFETY: fd is a verified TTY STDIN_FILENO.
        unsafe {
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(fd, &mut orig) != 0 {
                return Self { fd, orig, orig_flags: 0, active: false };
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            libc::tcsetattr(fd, libc::TCSANOW, &raw);
            let orig_flags = libc::fcntl(fd, libc::F_GETFL, 0);
            libc::fcntl(fd, libc::F_SETFL, orig_flags | libc::O_NONBLOCK);
            Self { fd, orig, orig_flags, active: true }
        }
    }
}

impl Drop for TermRawGuard {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: restores original saved termios and nonblocking flags on exit.
            unsafe {
                libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
                libc::fcntl(self.fd, libc::F_SETFL, self.orig_flags);
            }
        }
    }
}

fn glb_bounds(glb: &GlbDoc) -> (Vec3, f32) {
    let accs = glb.doc.get("accessors").and_then(|v| v.as_array());
    let meshes = glb.doc.get("meshes").and_then(|v| v.as_array());
    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    if let (Some(accs), Some(meshes)) = (accs, meshes) {
        for m in meshes {
            if let Some(prims) = m.get("primitives").and_then(|v| v.as_array()) {
                for pr in prims {
                    if let Some(pi) = pr
                        .get("attributes")
                        .and_then(|a| a.get("POSITION"))
                        .and_then(|v| v.as_u64())
                        && let Some(acc) = accs.get(pi as usize)
                        && let (Some(mn), Some(mx)) = (
                            acc.get("min").and_then(|v| v.as_array()),
                            acc.get("max").and_then(|v| v.as_array()),
                        )
                        && mn.len() >= 3
                        && mx.len() >= 3
                    {
                        bmin = bmin.min(Vec3::new(
                            mn[0].as_f64().unwrap_or(0.0) as f32,
                            mn[1].as_f64().unwrap_or(0.0) as f32,
                            mn[2].as_f64().unwrap_or(0.0) as f32,
                        ));
                        bmax = bmax.max(Vec3::new(
                            mx[0].as_f64().unwrap_or(0.0) as f32,
                            mx[1].as_f64().unwrap_or(0.0) as f32,
                            mx[2].as_f64().unwrap_or(0.0) as f32,
                        ));
                    }
                }
            }
        }
    }
    if bmin.x > bmax.x {
        return (Vec3::ZERO, 10.0);
    }
    let center = (bmin + bmax) * 0.5;
    let radius = ((bmax - bmin).length() * 0.5).max(1.0);
    (center, radius)
}

pub fn run_kitty_viewer(glb_path: &Path, cfg: &ViewerConfig) -> Result<serde_json::Value> {
    let doc = parse_glb(glb_path)?;
    let _clips = load_clips(&doc);
    let mut renderer = HeadlessRenderer::new()?;
    let shaders = builtin_shaders();
    let mut shader_idx = shaders
        .iter()
        .position(|s| s.name == cfg.initial_shader)
        .unwrap_or(0);

    let (center, radius) = glb_bounds(&doc);
    let mut yaw_deg: f32 = 35.0;
    let mut pitch_deg: f32 = 28.0;
    let mut dist_mul: f32 = 1.45;
    let mut intensity: f32 = 1.0;
    let mut paused = false;
    let mut sim_time: f32 = 0.0;
    let mut frames_rendered = 0usize;
    let mut last_ms;
    let (backend, adapter) = {
        let b = renderer.backend_info();
        (b.0.to_string(), b.1.to_string())
    };

    let _guard = if cfg.headless { None } else { Some(TermRawGuard::enter()) };
    let mut stdout = std::io::stdout();
    if !cfg.headless {
        let _ = write!(stdout, "\x1b[?25l\x1b[2J");
        let _ = stdout.flush();
    }

    let mut stdin = std::io::stdin();
    let mut keybuf = [0u8; 16];
    let mut last_tick = Instant::now();

    loop {
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f32().min(0.1);
        last_tick = now;
        if !paused {
            sim_time += dt.max(0.033);
        }

        let yr = yaw_deg.to_radians();
        let pr = pitch_deg.clamp(-80.0, 85.0).to_radians();
        let dist = (radius * dist_mul).max(1.5);
        let eye = center
            + Vec3::new(
                dist * pr.cos() * yr.sin(),
                dist * pr.sin(),
                dist * pr.cos() * yr.cos(),
            );

        let shader_name = shaders[shader_idx].name.clone();
        let opts = RenderOptions {
            width: cfg.width,
            height: cfg.height,
            shader: shader_name.clone(),
            time_s: sim_time,
            audio_level: 0.72,
            intensity,
            sky_rgb: [0.10, 0.16, 0.28],
            camera: Some(Camera {
                eye,
                target: center,
                fovy_deg: 46.0,
                near: (radius * 0.01).clamp(0.05, 1.0),
                far: (dist + radius * 4.0).max(200.0),
            }),
        };

        let res = renderer.render_glb(&doc, &opts)?;
        last_ms = res.elapsed_ms;
        frames_rendered += 1;

        if !cfg.headless {
            let kitty = emit_kitty_rgb(&res.rgb, res.width, res.height, 42, cfg.cols, cfg.rows);
            let hud = format!(
                "\x1b[?2026h\x1b[H\x1b[1;36mPROMETHEUS-RS VULKAN VIEW\x1b[0m | {adapter} ({backend}) | shader=\x1b[1;33m{shader_name}\x1b[0m | {:.1}ms ({:.0}fps) | yaw={:.0}° pitch={:.0}° int={:.2}\r\n\x1b[90m[←/→/a/d] yaw  [↑/↓/w/s] pitch  [+/-] zoom  [1-8/Tab] shader  [Space] play/pause  [[/]] intensity  [p] snap  [q] quit\x1b[0m\r\n{kitty}\x1b[?2026l",
                last_ms,
                1000.0 / last_ms.max(0.1),
                yaw_deg.rem_euclid(360.0),
                pitch_deg,
                intensity
            );
            let _ = stdout.write_all(hud.as_bytes());
            let _ = stdout.flush();

            if let Ok(n) = stdin.read(&mut keybuf)
                && n > 0
            {
                let s = &keybuf[..n];
                if s == b"\x1b" || s.contains(&b'q') || s.contains(&b'Q') {
                    break;
                } else if s.starts_with(b"\x1b[D") || s.contains(&b'a') {
                    yaw_deg -= 8.0;
                } else if s.starts_with(b"\x1b[C") || s.contains(&b'd') {
                    yaw_deg += 8.0;
                } else if s.starts_with(b"\x1b[A") || s.contains(&b'w') {
                    pitch_deg = (pitch_deg + 6.0).min(82.0);
                } else if s.starts_with(b"\x1b[B") || s.contains(&b's') {
                    pitch_deg = (pitch_deg - 6.0).max(-20.0);
                } else if s.contains(&b'+') || s.contains(&b'=') || s.contains(&b'z') {
                    dist_mul = (dist_mul * 0.90).max(0.35);
                } else if s.contains(&b'-') || s.contains(&b'x') {
                    dist_mul = (dist_mul * 1.12).min(4.0);
                } else if s.contains(&b'\t') || s.contains(&b'n') {
                    shader_idx = (shader_idx + 1) % shaders.len();
                } else if s.contains(&b' ') {
                    paused = !paused;
                } else if s.contains(&b'[') {
                    intensity = (intensity - 0.15).max(0.2);
                } else if s.contains(&b']') {
                    intensity = (intensity + 0.15).min(2.5);
                } else if s.contains(&b'p') {
                    let png = encode_rgb_png(res.width, res.height, &res.rgb);
                    let _ = std::fs::write("/tmp/prom_view_snap.png", png);
                } else if let Some(&d) = s.iter().find(|b| (**b >= b'1') && (**b <= b'8')) {
                    let idx = (d - b'1') as usize;
                    if idx < shaders.len() {
                        shader_idx = idx;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(16));
        } else {
            yaw_deg += 15.0;
            shader_idx = (shader_idx + 1) % shaders.len();
        }

        if let Some(max_f) = cfg.max_frames
            && frames_rendered >= max_f
        {
            break;
        }
    }

    if !cfg.headless {
        let _ = write!(stdout, "\x1b[?25h\r\n");
        let _ = stdout.flush();
    }

    Ok(serde_json::json!({
        "ok": true,
        "glb": glb_path.display().to_string(),
        "frames": frames_rendered,
        "last_ms": (last_ms * 100.0).round() / 100.0,
        "backend": backend,
        "adapter": adapter,
        "final_shader": shaders[shader_idx].name,
    }))
}
