//! Interactive whole-screen zero-flicker Kitty (`t=s` SHM / `o=z` D-Buf) &
//! row-diffed ANSI 24-bit live 3D Vulkan viewer (`prom view`) with live resize & Big Screen toggle.

use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use glam::Vec3;
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::pose::load_clips;
use prom_3d::{
    can_use_kitty_shm, cleanup_kitty_shm_for_pid, delete_kitty_image, emit_ansi_halfblock_diff,
    emit_kitty_double_buffered, emit_kitty_shm, parse_glb, supports_kitty,
};
use prom_render::{Camera, HeadlessRenderer, RenderOptions, builtin_shaders};

pub struct ViewerConfig {
    /// Pixel render width (`0` = auto-fit whole terminal aspect cleanly).
    pub width: u32,
    /// Pixel render height (`0` = auto-fit whole terminal aspect cleanly).
    pub height: u32,
    pub initial_shader: String,
    /// Terminal cell columns (`0` = full terminal width).
    pub cols: u16,
    /// Terminal cell rows (`0` = full terminal height minus footer/HUD).
    pub rows: u16,
    pub max_frames: Option<usize>,
    pub headless: bool,
    pub force_kitty: Option<bool>,
    pub big_screen: bool,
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
                return Self {
                    fd,
                    orig,
                    orig_flags: 0,
                    active: false,
                };
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            libc::tcsetattr(fd, libc::TCSANOW, &raw);
            let orig_flags = libc::fcntl(fd, libc::F_GETFL, 0);
            libc::fcntl(fd, libc::F_SETFL, orig_flags | libc::O_NONBLOCK);
            Self {
                fd,
                orig,
                orig_flags,
                active: true,
            }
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

fn query_terminal_winsize() -> (u16, u16) {
    // SAFETY: TIOCGWINSZ writes a C winsize struct for STDOUT_FILENO when attached to a TTY.
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return (ws.ws_col, ws.ws_row);
        }
    }
    (120, 36)
}

#[inline]
fn is_time_animated_shader(name: &str) -> bool {
    matches!(name, "echo" | "wave" | "cyber" | "crt")
}

fn compute_viewport_and_pixels(
    cfg: &ViewerConfig,
    big_screen: bool,
    term_cols: u16,
    term_rows: u16,
    use_kitty: bool,
) -> (u16, u16, u16, u32, u32) {
    let header_reserve = if big_screen { 1 } else { 2 };
    let vp_cols = if cfg.cols == 0 {
        term_cols.max(24)
    } else {
        cfg.cols.min(term_cols).max(24)
    };
    let vp_rows = if cfg.rows == 0 {
        term_rows.saturating_sub(header_reserve).max(10)
    } else {
        cfg.rows.min(term_rows.saturating_sub(header_reserve)).max(10)
    };
    let img_row = if big_screen { 1 } else { 3 };

    let (pw, ph) = if cfg.width > 0 && cfg.height > 0 {
        (cfg.width, cfg.height)
    } else if use_kitty {
        // Approximate terminal cell pixel aspect (8x16 px/cell), capped for sub-millisecond Vulkan + SHM speed.
        let raw_w = (vp_cols as u32) * 8;
        let raw_h = (vp_rows as u32) * 16;
        let scale = (840.0 / raw_w.max(1) as f32).min(520.0 / raw_h.max(1) as f32).min(1.0);
        let w = (((raw_w as f32 * scale) as u32) & !1).clamp(320, 840);
        let h = (((raw_h as f32 * scale) as u32) & !1).clamp(200, 520);
        (w, h)
    } else {
        let w = ((vp_cols as u32) * 2).clamp(160, 400);
        let h = ((vp_rows as u32) * 2).clamp(80, 220);
        (w, h)
    };

    (vp_cols, vp_rows, img_row, pw, ph)
}

pub fn run_kitty_viewer(glb_path: &Path, cfg: &ViewerConfig) -> Result<serde_json::Value> {
    let doc = parse_glb(glb_path)?;
    let _clips = load_clips(&doc);
    let mut renderer = HeadlessRenderer::new()?;
    let uploaded = renderer.upload_glb(&doc)?;

    let shaders = builtin_shaders();
    let mut shader_idx = shaders
        .iter()
        .position(|s| s.name == cfg.initial_shader)
        .unwrap_or(0);

    let (bmin, bmax) = uploaded.bounds();
    let (center, radius) = if bmin.x <= bmax.x && bmin.is_finite() {
        ((bmin + bmax) * 0.5, ((bmax - bmin).length() * 0.5).max(1.0))
    } else {
        (Vec3::ZERO, 10.0)
    };

    let mut yaw_deg: f32 = 35.0;
    let mut pitch_deg: f32 = 28.0;
    let mut dist_mul: f32 = 1.45;
    let mut intensity: f32 = 1.0;
    let mut pulse_boost: f32 = 0.0;
    let mut paused = false;
    let clips = uploaded.clips().to_vec();
    let mut clip_idx: usize = 0;
    let mut anim_playing = !clips.is_empty();
    let mut anim_time: f32 = 0.0;
    let mut big_screen = cfg.big_screen;
    let mut sim_time: f32 = 0.0;
    let mut frames_rendered = 0usize;
    let mut last_ms = 0.0f64;

    let (backend, adapter) = {
        let b = renderer.backend_info();
        (b.0.to_string(), b.1.to_string())
    };
    let use_kitty = cfg.force_kitty.unwrap_or_else(supports_kitty);
    let use_shm = use_kitty && can_use_kitty_shm() && cfg.max_frames.is_none();
    let mode_lbl = if use_shm {
        "Kitty-SHM"
    } else if use_kitty {
        "Kitty-Zlib"
    } else {
        "ANSI-Diff"
    };

    let _guard = if cfg.headless {
        None
    } else {
        Some(TermRawGuard::enter())
    };
    let mut stdout = std::io::stdout();
    if !cfg.headless {
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J");
        let _ = stdout.flush();
    }

    let mut stdin = std::io::stdin();
    let mut keybuf = [0u8; 64];
    let mut last_tick = Instant::now();
    let mut dirty = true;
    let mut snap_requested = false;
    let mut front_id: Option<u32> = None;
    let mut next_back_id: u32 = 42;
    let mut prev_hud = String::new();
    let mut prev_ansi_rows: Vec<String> = Vec::new();
    let mut bytes_sent_last = 0usize;
    let mut shm_seq = 0u64;
    let mut last_term = query_terminal_winsize();
    let anim_interval = if use_shm {
        Duration::from_millis(20)
    } else if use_kitty {
        Duration::from_millis(45)
    } else {
        Duration::from_millis(85)
    };

    loop {
        let mut quit = false;
        if !cfg.headless {
            let cur_term = query_terminal_winsize();
            if cur_term != last_term {
                last_term = cur_term;
                prev_hud.clear();
                prev_ansi_rows.clear();
                let _ = write!(stdout, "\x1b[2J");
                dirty = true;
            }
            loop {
                match stdin.read(&mut keybuf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let s = &keybuf[..n];
                        if s == b"\x1b" || s.contains(&b'q') || s.contains(&b'Q') {
                            quit = true;
                            break;
                        }
                        if s.starts_with(b"\x1b[D") || s.contains(&b'a') {
                            yaw_deg -= 8.0;
                            dirty = true;
                        }
                        if s.starts_with(b"\x1b[C") || s.contains(&b'd') {
                            yaw_deg += 8.0;
                            dirty = true;
                        }
                        if s.starts_with(b"\x1b[A") || s.contains(&b'w') {
                            pitch_deg = (pitch_deg + 6.0).min(82.0);
                            dirty = true;
                        }
                        if s.starts_with(b"\x1b[B") || s.contains(&b's') {
                            pitch_deg = (pitch_deg - 6.0).max(-20.0);
                            dirty = true;
                        }
                        if s.contains(&b'+') || s.contains(&b'=') || s.contains(&b'z') {
                            dist_mul = (dist_mul * 0.90).max(0.35);
                            dirty = true;
                        }
                        if s.contains(&b'-') || s.contains(&b'x') {
                            dist_mul = (dist_mul * 1.12).min(4.0);
                            dirty = true;
                        }
                        if s.contains(&b'\t') || s.contains(&b'n') {
                            shader_idx = (shader_idx + 1) % shaders.len();
                            dirty = true;
                        }
                        if s.contains(&b'e') {
                            shader_idx = shaders
                                .iter()
                                .position(|x| x.name == "echo")
                                .unwrap_or(shader_idx);
                            pulse_boost = 1.0;
                            paused = false;
                            dirty = true;
                        }
                        if s.contains(&b'b') || s.contains(&b'B') {
                            big_screen = !big_screen;
                            prev_hud.clear();
                            prev_ansi_rows.clear();
                            let _ = write!(stdout, "\x1b[2J");
                            dirty = true;
                        }
                        if (s.contains(&b'm') || s.contains(&b'M')) && !clips.is_empty() {
                            clip_idx = (clip_idx + 1) % clips.len();
                            anim_time = 0.0;
                            dirty = true;
                        }
                        if s.contains(&b'k') || s.contains(&b'K') {
                            anim_playing = !anim_playing;
                            dirty = true;
                        }
                        if s.contains(&b' ') {
                            paused = !paused;
                            dirty = true;
                        }
                        if s.contains(&b'[') {
                            intensity = (intensity - 0.15).max(0.2);
                            dirty = true;
                        }
                        if s.contains(&b']') {
                            intensity = (intensity + 0.15).min(2.0);
                            dirty = true;
                        }
                        if s.contains(&b'p') {
                            snap_requested = true;
                            dirty = true;
                        }
                        if let Some(&d) = s.iter().find(|b| (**b >= b'1') && (**b <= b'8')) {
                            let idx = (d - b'1') as usize;
                            if idx < shaders.len() {
                                shader_idx = idx;
                                dirty = true;
                            }
                        }
                    }
                }
            }
        }
        if quit {
            break;
        }

        let now = Instant::now();
        let elapsed_dt = now.duration_since(last_tick);
        let shader_name = shaders[shader_idx].name.clone();
        let animated = !paused
            && (is_time_animated_shader(&shader_name)
                || pulse_boost > 0.0
                || (anim_playing && !clips.is_empty()));

        if cfg.headless || dirty || (animated && elapsed_dt >= anim_interval) {
            let dt = elapsed_dt.as_secs_f32().clamp(0.001, 0.15);
            last_tick = now;
            if !paused {
                sim_time += dt;
                if anim_playing && !clips.is_empty() {
                    anim_time += dt;
                }
            }
            if pulse_boost > 0.0 {
                pulse_boost = (pulse_boost - dt * 0.9).max(0.0);
            }
            dirty = false;

            let (vp_cols, vp_rows, img_row, px_w, px_h) = compute_viewport_and_pixels(
                cfg,
                big_screen,
                last_term.0,
                last_term.1,
                use_kitty,
            );

            let yr = yaw_deg.to_radians();
            let pr = pitch_deg.clamp(-80.0, 85.0).to_radians();
            let dist = (radius * dist_mul).max(1.5);
            let eye = center
                + Vec3::new(
                    dist * pr.cos() * yr.sin(),
                    dist * pr.sin(),
                    dist * pr.cos() * yr.cos(),
                );

            let opts = RenderOptions {
                width: px_w,
                height: px_h,
                shader: shader_name.clone(),
                time_s: sim_time,
                audio_level: (0.72 + pulse_boost * 1.1).min(2.0),
                intensity: (intensity + pulse_boost * 0.35).min(2.0),
                sky_rgb: [0.10, 0.16, 0.28],
                camera: Some(Camera {
                    eye,
                    target: center,
                    fovy_deg: 46.0,
                    near: (radius * 0.01).clamp(0.05, 1.0),
                    far: (dist + radius * 4.0).max(200.0),
                }),
                clip_idx,
                clip_time_s: anim_time,
            };

            let res = renderer.render_uploaded(&uploaded, &opts)?;
            last_ms = res.elapsed_ms;
            frames_rendered += 1;

            if snap_requested {
                snap_requested = false;
                let png = encode_rgb_png(res.width, res.height, &res.rgb);
                let _ = std::fs::write("/tmp/prom_view_snap.png", png);
            }

            if !cfg.headless {
                let img_seq = if use_kitty {
                    shm_seq += 1;
                    if use_shm
                        && let Some(shm_pkt) = emit_kitty_shm(
                            &res.rgb, res.width, res.height, 42, 1, shm_seq, vp_cols, vp_rows,
                            img_row, 1,
                        )
                    {
                        shm_pkt
                    } else {
                        let back = next_back_id;
                        let old_front = front_id;
                        let seq = emit_kitty_double_buffered(
                            &res.rgb,
                            res.width,
                            res.height,
                            back,
                            old_front,
                            vp_cols,
                            vp_rows,
                            img_row,
                            1,
                        );
                        front_id = Some(back);
                        next_back_id = if back == 42 { 43 } else { 42 };
                        seq
                    }
                } else {
                    let q_shift = if animated { 3 } else { 0 };
                    emit_ansi_halfblock_diff(
                        &res.rgb,
                        res.width,
                        res.height,
                        vp_cols,
                        vp_rows,
                        img_row,
                        1,
                        q_shift,
                        &mut prev_ansi_rows,
                    )
                };

                let clip_lbl = clips
                    .get(clip_idx)
                    .map(|c| format!(" | clip:{}", c.name))
                    .unwrap_or_default();
                let hud_line = if big_screen {
                    format!(
                        "\x1b[{};1H\x1b[K\x1b[1;36mPROM-RS {mode_lbl}\x1b[0m {vp_cols}x{vp_rows} | \x1b[1;33m{shader_name}\x1b[0m{clip_lbl} | {:.1}ms | yaw={:.0}° pitch={:.0}°{} \x1b[90m[←→↑↓ orbit · 1-8/Tab shader · m/k anim · e ping · b HUD · q quit]\x1b[0m",
                        last_term.1,
                        last_ms,
                        yaw_deg.rem_euclid(360.0),
                        pitch_deg,
                        if paused { " [PAUSED]" } else { "" },
                    )
                } else {
                    format!(
                        "\x1b[1;1H\x1b[K\x1b[1;36mPROMETHEUS-RS {mode_lbl}\x1b[0m | {adapter} ({backend}) | shader=\x1b[1;33m{shader_name}\x1b[0m{clip_lbl} | {:.1}ms | {px_w}x{px_h} | yaw={:.0}° pitch={:.0}° int={:.2}{}\x1b[2;1H\x1b[K\x1b[90m[←→↑↓/wasd] orbit [+/-] zoom [1-8/Tab] shader [m/k] clip/anim [e] ping [b] full-screen [Space] pause [p] snap [q] quit\x1b[0m",
                        last_ms,
                        yaw_deg.rem_euclid(360.0),
                        pitch_deg,
                        intensity,
                        if paused { " [PAUSED]" } else { "" },
                    )
                };
                let hud_patch = if hud_line != prev_hud {
                    prev_hud = hud_line.clone();
                    hud_line
                } else {
                    String::new()
                };

                let frame_pkt = format!("\x1b[?2026h{hud_patch}{img_seq}\x1b[?2026l");
                bytes_sent_last = frame_pkt.len();
                let _ = stdout.write_all(frame_pkt.as_bytes());
                let _ = stdout.flush();
            } else {
                yaw_deg += 15.0;
                shader_idx = (shader_idx + 1) % shaders.len();
                dirty = true;
            }

            if let Some(max_f) = cfg.max_frames
                && frames_rendered >= max_f
            {
                break;
            }
        } else {
            std::thread::sleep(Duration::from_millis(8));
        }
    }

    if !cfg.headless {
        if use_kitty {
            let _ = write!(stdout, "{}{}", delete_kitty_image(42), delete_kitty_image(43));
            cleanup_kitty_shm_for_pid();
        }
        let _ = write!(stdout, "\x1b[?1049l\x1b[?25h\x1b[0m");
        let _ = stdout.flush();
    }

    Ok(serde_json::json!({
        "ok": true,
        "glb": glb_path.display().to_string(),
        "mode": mode_lbl,
        "big_screen": big_screen,
        "frames": frames_rendered,
        "last_ms": (last_ms * 100.0).round() / 100.0,
        "bytes_sent_last": bytes_sent_last,
        "backend": backend,
        "adapter": adapter,
        "final_shader": shaders[shader_idx].name,
    }))
}
