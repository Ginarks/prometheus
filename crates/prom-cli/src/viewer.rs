//! Interactive whole-screen zero-flicker Kitty (`t=s` SHM / `o=z` D-Buf) &
//! row-diffed ANSI 24-bit live 3D Vulkan viewer (`prom view`) styled with the shared
//! Prometheus slate/cyan/amber pill HUD and safe `poll()` raw-mode input.

use std::io::Write;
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

use crate::tui_theme::{Key, TermRawGuard, drain_stdin_poll, parse_keys, query_winsize};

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
        (cfg.width.clamp(16, 4096), cfg.height.clamp(16, 4096))
    } else if use_kitty {
        let raw_w = (vp_cols as u32) * 8;
        let raw_h = (vp_rows as u32) * 16;
        let scale = (840.0 / raw_w.max(1) as f32)
            .min(520.0 / raw_h.max(1) as f32)
            .min(1.0);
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
        Some(TermRawGuard::enter(false))
    };
    let mut stdout = std::io::stdout();
    if !cfg.headless {
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J");
        let _ = stdout.flush();
    }

    let mut last_tick = Instant::now();
    let mut dirty = true;
    let mut snap_requested = false;
    let mut front_id: Option<u32> = None;
    let mut next_back_id: u32 = 42;
    let mut prev_hud = String::new();
    let mut prev_ansi_rows: Vec<String> = Vec::new();
    let mut bytes_sent_last = 0usize;
    let mut shm_seq = 0u64;
    let (wc, wr) = query_winsize();
    let mut last_term = (wc as u16, wr as u16);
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
            let (cw, ch) = query_winsize();
            let cur_term = (cw as u16, ch as u16);
            if cur_term != last_term {
                last_term = cur_term;
                prev_hud.clear();
                prev_ansi_rows.clear();
                let _ = write!(stdout, "\x1b[2J");
                dirty = true;
            }
            let raw = drain_stdin_poll(0);
            for key in parse_keys(&raw) {
                match key {
                    Key::Esc | Key::CtrlC | Key::CtrlD | Key::Char('q') | Key::Char('Q') => {
                        quit = true;
                        break;
                    }
                    Key::Left | Key::Char('a') | Key::Char('h') => {
                        yaw_deg -= 8.0;
                        dirty = true;
                    }
                    Key::Right | Key::Char('d') | Key::Char('l') => {
                        yaw_deg += 8.0;
                        dirty = true;
                    }
                    Key::CtrlLeft => {
                        yaw_deg -= 24.0;
                        dirty = true;
                    }
                    Key::CtrlRight => {
                        yaw_deg += 24.0;
                        dirty = true;
                    }
                    Key::Up | Key::Char('w') => {
                        pitch_deg = (pitch_deg + 6.0).min(82.0);
                        dirty = true;
                    }
                    Key::Down | Key::Char('s') => {
                        pitch_deg = (pitch_deg - 6.0).max(-20.0);
                        dirty = true;
                    }
                    Key::Char('r') | Key::Char('R') => {
                        yaw_deg = 24.0;
                        pitch_deg = 20.0;
                        dist_mul = 1.0;
                        dirty = true;
                    }
                    Key::Char('+') | Key::Char('=') | Key::Char('z') => {
                        dist_mul = (dist_mul * 0.90).max(0.35);
                        dirty = true;
                    }
                    Key::Char('-') | Key::Char('x') => {
                        dist_mul = (dist_mul * 1.12).min(4.0);
                        dirty = true;
                    }
                    Key::Tab | Key::Char('n') => {
                        shader_idx = (shader_idx + 1) % shaders.len();
                        dirty = true;
                    }
                    Key::BackTab => {
                        shader_idx = if shader_idx == 0 { shaders.len() - 1 } else { shader_idx - 1 };
                        dirty = true;
                    }
                    Key::Char('e') => {
                        shader_idx = shaders
                            .iter()
                            .position(|x| x.name == "echo")
                            .unwrap_or(shader_idx);
                        pulse_boost = 1.0;
                        paused = false;
                        dirty = true;
                    }
                    Key::Char('b') | Key::Char('B') => {
                        big_screen = !big_screen;
                        prev_hud.clear();
                        prev_ansi_rows.clear();
                        let _ = write!(stdout, "\x1b[2J");
                        dirty = true;
                    }
                    Key::Char('m') | Key::Char('M') if !clips.is_empty() => {
                        clip_idx = (clip_idx + 1) % clips.len();
                        anim_time = 0.0;
                        dirty = true;
                    }
                    Key::Char('k') | Key::Char('K') => {
                        anim_playing = !anim_playing;
                        dirty = true;
                    }
                    Key::Char(' ') => {
                        paused = !paused;
                        dirty = true;
                    }
                    Key::Char('[') => {
                        intensity = (intensity - 0.15).max(0.2);
                        dirty = true;
                    }
                    Key::Char(']') => {
                        intensity = (intensity + 0.15).min(2.0);
                        dirty = true;
                    }
                    Key::Char('p') => {
                        snap_requested = true;
                        dirty = true;
                    }
                    Key::Char(d @ '1'..='8') => {
                        let idx = (d as u8 - b'1') as usize;
                        if idx < shaders.len() {
                            shader_idx = idx;
                            dirty = true;
                        }
                    }
                    _ => {}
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
                let _ = prom_core::atomic_write_bytes(&prom_core::prom_temp_path("prom_view_snap.png"), &png);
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
                let pause_pill = if paused {
                    " \x1b[48;5;58m\x1b[1;37m PAUSED \x1b[0m\x1b[48;5;235m"
                } else {
                    ""
                };
                let hud_line = if big_screen {
                    format!(
                        "\x1b[{};1H\x1b[48;5;31m\x1b[1;37m VIEW \x1b[0m\x1b[48;5;235m \x1b[1;36m{mode_lbl}\x1b[0m\x1b[48;5;235m\x1b[38;5;252m {vp_cols}x{vp_rows} | \x1b[1;33m{shader_name}\x1b[0m\x1b[48;5;235m{clip_lbl} | {:.1}ms | yaw={:.0}° pitch={:.0}°{pause_pill} \x1b[38;5;244m[←→↑↓ orbit · 1-8/Tab shader · m/k anim · e ping · b HUD · q quit]\x1b[0m\x1b[K",
                        last_term.1,
                        last_ms,
                        yaw_deg.rem_euclid(360.0),
                        pitch_deg,
                    )
                } else {
                    format!(
                        "\x1b[1;1H\x1b[48;5;31m\x1b[1;37m PROMETHEUS VIEW \x1b[0m\x1b[48;5;235m \x1b[1;36m{mode_lbl}\x1b[0m\x1b[48;5;235m\x1b[38;5;252m | {adapter} ({backend}) | shader=\x1b[1;33m{shader_name}\x1b[0m\x1b[48;5;235m{clip_lbl} | {:.1}ms | {px_w}x{px_h} | yaw={:.0}° pitch={:.0}° int={:.2}{pause_pill}\x1b[0m\x1b[K\x1b[2;1H\x1b[48;5;236m\x1b[38;5;248m [←→↑↓/wasd] orbit  [+/-] zoom  [1-8/Tab] shader  [m/k] clip/anim  [e] ping  [b] full-screen  [Space] pause  [p] snap  [q] quit\x1b[0m\x1b[K",
                        last_ms,
                        yaw_deg.rem_euclid(360.0),
                        pitch_deg,
                        intensity,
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

/// Interactive native Vulkan cockpit (`prom cockpit`) pairing `render_cockpit_frame_rgb`
/// with a live `UiIpcServer` over Kitty SHM or 24-bit ANSI halfblocks.
pub fn run_cockpit_viewer(glb_opt: Option<&Path>, cfg: &ViewerConfig) -> Result<serde_json::Value> {
    use std::sync::{Arc, Mutex};
    use prom_cua::{
        UiAction, UiIpcServer, UiNode, UiNodeKind, UiSnapshot, default_ui_socket_path,
        now_unix_ms, render_cockpit_frame_rgb, write_ui_snapshot,
    };

    let glb_doc = glb_opt.map(prom_3d::parse_glb).transpose()?;
    let mut renderer = HeadlessRenderer::new()?;
    let (backend, adapter) = {
        let b = renderer.backend_info();
        (b.0.to_string(), b.1.to_string())
    };
    let shaders = builtin_shaders();
    let mut shader_idx = shaders
        .iter()
        .position(|s| s.name.eq_ignore_ascii_case(&cfg.initial_shader))
        .unwrap_or(0);
    let (wc, wr) = query_winsize();
    let px_w = if cfg.width > 0 { cfg.width } else { ((wc as u32) * 10).clamp(320, 1280) };
    let px_h = if cfg.height > 0 { cfg.height } else { ((wr as u32).saturating_sub(2) * 20).clamp(200, 720) };
    let split_x = (px_w / 3).clamp(120, 420);

    let init_snap = UiSnapshot {
        ts_ms: now_unix_ms(),
        surface: "prom-cockpit".into(),
        width: px_w,
        height: px_h,
        layout: "cockpit".into(),
        model: "local".into(),
        active_tab: "Viewport3d".into(),
        activity: "cockpit ready".into(),
        nodes: vec![
            UiNode {
                id: "pane.status".into(),
                kind: UiNodeKind::Pane,
                label: "Status & IPC".into(),
                bounds: [0, 0, split_x, px_h],
                value: Some(format!("shader={}", shaders[shader_idx].name)),
                focused: false,
                enabled: true,
                actions: vec!["focus".into()],
            },
            UiNode {
                id: "viewport.3d".into(),
                kind: UiNodeKind::Viewport3d,
                label: "Vulkan Viewport".into(),
                bounds: [split_x + 4, 0, px_w.saturating_sub(split_x + 4), px_h],
                value: Some(format!("shader={};yaw=35.0;pitch=25.0;zoom=1.00", shaders[shader_idx].name)),
                focused: true,
                enabled: true,
                actions: vec!["focus".into(), "orbit".into(), "set_shader".into()],
            },
        ],
    };
    write_ui_snapshot(&init_snap);
    let shared_snap = Arc::new(Mutex::new(init_snap));
    let sock_path = default_ui_socket_path();
    let (ui_tx, ui_rx) = std::sync::mpsc::channel::<UiAction>();
    let _ui_srv = UiIpcServer::bind_with_events(&sock_path, shared_snap.clone(), Some(ui_tx))?;

    let use_kitty = cfg.force_kitty.unwrap_or_else(supports_kitty);
    let use_shm = use_kitty && can_use_kitty_shm() && cfg.max_frames.is_none();
    let _guard = if cfg.headless { None } else { Some(TermRawGuard::enter(false)) };
    let mut stdout = std::io::stdout();
    if !cfg.headless {
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J");
        let _ = stdout.flush();
    }

    let mut frames_rendered = 0usize;
    let mut last_ms;
    let mut prev_ansi_rows: Vec<String> = Vec::new();
    let mut shm_seq = 0u64;
    let mut dirty = true;

    loop {
        while let Ok(act) = ui_rx.try_recv() {
            if let UiAction::SetShader { shader, .. } = act
                && let Some(idx) = shaders.iter().position(|s| s.name.eq_ignore_ascii_case(&shader))
            {
                shader_idx = idx;
            }
            dirty = true;
        }
        if !cfg.headless {
            let raw = drain_stdin_poll(12);
            for key in parse_keys(&raw) {
                match key {
                    Key::Esc | Key::CtrlC | Key::CtrlD | Key::Char('q') | Key::Char('Q') => {
                        if use_kitty {
                            let _ = write!(stdout, "{}", delete_kitty_image(44));
                            cleanup_kitty_shm_for_pid();
                        }
                        let _ = write!(stdout, "\x1b[?1049l\x1b[?25h\x1b[0m");
                        let _ = stdout.flush();
                        return Ok(serde_json::json!({
                            "ok": true,
                            "frames": frames_rendered,
                            "socket": sock_path.display().to_string(),
                            "backend": backend,
                            "adapter": adapter,
                            "final_shader": shaders[shader_idx].name,
                        }));
                    }
                    Key::Tab | Key::Char('n') => {
                        shader_idx = (shader_idx + 1) % shaders.len();
                        if let Ok(mut g) = shared_snap.lock() {
                            let _ = prom_cua::apply_ui_action(
                                &mut g,
                                &UiAction::SetShader {
                                    id: "viewport.3d".into(),
                                    shader: shaders[shader_idx].name.clone(),
                                },
                            );
                        }
                        dirty = true;
                    }
                    _ => {}
                }
            }
        }
        if dirty {
            let t0 = Instant::now();
            let snap_cur = shared_snap.lock().unwrap().clone();
            let rgb = render_cockpit_frame_rgb(&mut renderer, &snap_cur, glb_doc.as_ref())?;
            last_ms = t0.elapsed().as_secs_f64() * 1000.0;
            frames_rendered += 1;
            dirty = cfg.headless;

            if !cfg.headless {
                let (tw, th) = query_winsize();
                let vp_cols = (tw as u16).max(20);
                let vp_rows = (th as u16).saturating_sub(2).max(8);
                let img_seq = if use_kitty {
                    shm_seq += 1;
                    if use_shm
                        && let Some(pkt) = emit_kitty_shm(
                            &rgb, snap_cur.width, snap_cur.height, 44, 1, shm_seq, vp_cols, vp_rows, 2, 1,
                        )
                    {
                        pkt
                    } else {
                        emit_kitty_double_buffered(
                            &rgb, snap_cur.width, snap_cur.height, 44, None, vp_cols, vp_rows, 2, 1,
                        )
                    }
                } else {
                    emit_ansi_halfblock_diff(
                        &rgb, snap_cur.width, snap_cur.height, vp_cols, vp_rows, 2, 1, 0, &mut prev_ansi_rows,
                    )
                };
                let hud = format!(
                    "\x1b[1;1H\x1b[48;5;31m\x1b[1;37m PROMETHEUS COCKPIT \x1b[0m\x1b[48;5;235m shader=\x1b[1;33m{}\x1b[0m | {:.1}ms | sock={} [Tab shader · q quit]\x1b[K",
                    shaders[shader_idx].name,
                    last_ms,
                    sock_path.display()
                );
                let pkt = format!("\x1b[?2026h{hud}{img_seq}\x1b[?2026l");
                let _ = stdout.write_all(pkt.as_bytes());
                let _ = stdout.flush();
            }
            if let Some(max_f) = cfg.max_frames
                && frames_rendered >= max_f
            {
                break;
            }
        }
    }

    if !cfg.headless {
        if use_kitty {
            let _ = write!(stdout, "{}", delete_kitty_image(44));
            cleanup_kitty_shm_for_pid();
        }
        let _ = write!(stdout, "\x1b[?1049l\x1b[?25h\x1b[0m");
        let _ = stdout.flush();
    }

    Ok(serde_json::json!({
        "ok": true,
        "frames": frames_rendered,
        "last_ms": (last_ms * 100.0).round() / 100.0,
        "socket": sock_path.display().to_string(),
        "backend": backend,
        "adapter": adapter,
        "final_shader": shaders[shader_idx].name,
    }))
}
