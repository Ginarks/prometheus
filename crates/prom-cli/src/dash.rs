//! Interactive dual-pane Prometheus Command Center (`prom dash`).
//!
//! Styled identically to `prom live` (slate/cyan/amber/emerald pills + zero-flicker `\x1b[?2026h`
//! synchronized updates). Shows live GPU VRAM, API key status, local GGUFs, price-ranked NanoGPT
//! models, hybrid swarm plan, macros, and CUA capabilities — and launches `prom live` directly!

use std::io::Write;

use anyhow::Result;
use prom_agent::LlmClient;
use prom_core::{
    Lane, MacroSpec, ModelInventory, OnlineMode, RemoteModelEntry, SwarmPlan,
    default_macros_dir, default_model_roots, default_remote_cache_path, detect_vram_mb,
    load_macros, load_preferred_remote_model, load_ranked_remote_models, plan_swarm_mix,
    resolve_remote_api_key, resolve_remote_base_url, scan_local_models,
};
use prom_cua::{BackendCapabilities, cua_brain_presets, detect_capabilities};

use crate::tui_theme::{
    Key, TermRawGuard, drain_stdin_poll, format_ctx, pad_to, parse_keys, pill_badge, pill_mode,
    query_winsize, short_model, truncate_chars,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DashTab {
    Remote,
    Local,
    Swarm,
    Macros,
    Cua,
}

impl DashTab {
    fn next(self) -> Self {
        match self {
            DashTab::Remote => DashTab::Local,
            DashTab::Local => DashTab::Swarm,
            DashTab::Swarm => DashTab::Macros,
            DashTab::Macros => DashTab::Cua,
            DashTab::Cua => DashTab::Remote,
        }
    }

    fn prev(self) -> Self {
        match self {
            DashTab::Remote => DashTab::Cua,
            DashTab::Local => DashTab::Remote,
            DashTab::Swarm => DashTab::Local,
            DashTab::Macros => DashTab::Swarm,
            DashTab::Cua => DashTab::Macros,
        }
    }
}

pub enum DashAction {
    Quit,
    LaunchLive {
        mode: OnlineMode,
        remote_model: Option<String>,
    },
}

struct DashState {
    vram_mb: u64,
    api_key: Option<String>,
    preferred_remote: Option<String>,
    local_server_model: Option<String>,
    remote_models: Vec<RemoteModelEntry>,
    local_inv: ModelInventory,
    swarm: SwarmPlan,
    macros: Vec<MacroSpec>,
    cua_caps: BackendCapabilities,
    tab: DashTab,
    cursor: usize,
    status: String,
    dirty: bool,
    exit_action: Option<DashAction>,
}

fn render_dash(st: &DashState, cols: usize, rows: usize) -> String {
    let mut out = String::with_capacity(cols * rows * 2);
    out.push_str("\x1b[?2026h\x1b[?25l");

    let body_rows = rows.saturating_sub(4).max(8);
    let left_w = prom_core::safe_clamp((cols as f32 * 0.42) as usize, 28, cols.saturating_sub(28).max(12));
    let right_w = cols.saturating_sub(left_w + 1).max(24);
    let inner_l = left_w.saturating_sub(2).max(12);
    let inner_r = right_w.saturating_sub(2).max(12);

    // Top bar
    let key_badge = if st.api_key.is_some() {
        pill_badge("OK")
    } else {
        pill_badge("WARN")
    };
    out.push_str(&format!(
        "\x1b[1;1H\x1b[48;5;31m\x1b[1;37m PROMETHEUS DASH \x1b[0m\x1b[48;5;235m {} {key_badge}\x1b[48;5;235m\x1b[38;5;252m  l:Live Online  o:Live Offline  s:Sync  Tab:tab  q:quit\x1b[0m\x1b[K",
        pill_mode(OnlineMode::Hybrid)
    ));

    // Pane headers
    let tabs = [
        (DashTab::Remote, format!("1:NanoGPT({})", st.remote_models.len())),
        (DashTab::Local, format!("2:Local({})", st.local_inv.models.len())),
        (DashTab::Swarm, "3:Swarm".to_string()),
        (DashTab::Macros, format!("4:Macros({})", st.macros.len())),
        (DashTab::Cua, "5:CUA".to_string()),
    ];
    let mut rhdr = String::new();
    let mut rlen = 0usize;
    for (t, lbl) in &tabs {
        let seg = format!(" {lbl} ");
        rlen += seg.chars().count();
        if *t == st.tab {
            rhdr.push_str(&format!("\x1b[48;5;31m\x1b[1;37m{seg}\x1b[0m"));
        } else {
            rhdr.push_str(&format!("\x1b[48;5;237m\x1b[38;5;248m{seg}\x1b[0m"));
        }
    }
    let pad_r = right_w.saturating_sub(rlen);
    out.push_str(&format!(
        "\x1b[2;1H\x1b[48;5;236m\x1b[1;36m{}\x1b[0m\x1b[38;5;240m│\x1b[0m{rhdr}\x1b[48;5;236m{}\x1b[0m\x1b[K",
        pad_to(" ● SYSTEM OVERVIEW", left_w),
        " ".repeat(pad_r)
    ));

    // Left overview column
    let top_remote = st
        .remote_models
        .first()
        .map(|m| format!("{} ({})", short_model(&m.id), m.price_label()))
        .unwrap_or_else(|| "none cached (press s)".into());
    let left_lines: Vec<(&str, String)> = vec![
        ("\x1b[1;36m", "Hardware & Runtime".into()),
        ("\x1b[38;5;240m", "─".repeat(inner_l)),
        ("\x1b[38;5;252m", format!("VRAM:          {} MiB", st.vram_mb)),
        (
            "\x1b[38;5;252m",
            format!("NanoGPT Key:   {}", if st.api_key.is_some() { "configured" } else { "missing" }),
        ),
        (
            "\x1b[38;5;252m",
            format!(
                "Local :8080:   {}",
                st.local_server_model.as_deref().unwrap_or("offline")
            ),
        ),
        (
            "\x1b[38;5;252m",
            format!(
                "Default TEE:   {}",
                st.preferred_remote.as_deref().unwrap_or("auto cheapest")
            ),
        ),
        ("\x1b[38;5;114m", format!("Cheapest #1:   {top_remote}")),
        ("", String::new()),
        ("\x1b[1;36m", "Desktop CUA & Macros".into()),
        ("\x1b[38;5;240m", "─".repeat(inner_l)),
        ("\x1b[38;5;252m", format!("Session:       {:?}", st.cua_caps.session)),
        (
            "\x1b[38;5;252m",
            format!(
                "Capture:       {}",
                st.cua_caps.capture_tool.as_deref().unwrap_or("none")
            ),
        ),
        (
            "\x1b[38;5;252m",
            format!(
                "Input:         {}",
                st.cua_caps.input_tool.as_deref().unwrap_or("none")
            ),
        ),
        ("\x1b[38;5;252m", format!("Saved Macros:  {}", st.macros.len())),
        ("", String::new()),
        ("\x1b[1;33m", "Quick Actions".into()),
        ("\x1b[38;5;240m", "─".repeat(inner_l)),
        ("\x1b[38;5;117m", "  [l]     Launch Live (Online TEE)".into()),
        ("\x1b[38;5;117m", "  [o]     Launch Live (Local Dory)".into()),
        ("\x1b[38;5;117m", "  [Enter] Launch Selected Model".into()),
        ("\x1b[38;5;117m", "  [s]     Sync Live NanoGPT Catalog".into()),
        ("\x1b[38;5;117m", "  [r]     Rescan Local GGUFs".into()),
    ];

    // Right tab content
    let mut right_lines: Vec<(&str, String)> = Vec::new();
    match st.tab {
        DashTab::Remote => {
            right_lines.push((
                "\x1b[38;5;245m",
                "Price-ranked NanoGPT (↑/↓ select, Enter launch, s sync)".into(),
            ));
            right_lines.push(("\x1b[38;5;240m", "─".repeat(inner_r)));
            let win = body_rows.saturating_sub(3).max(4);
            let cur = st.cursor.min(st.remote_models.len().saturating_sub(1));
            let off = cur.saturating_sub(win / 2);
            for (i, m) in st.remote_models.iter().enumerate().skip(off).take(win) {
                let col = if i == cur {
                    "\x1b[48;5;24m\x1b[1;37m"
                } else if m.is_uncensored {
                    "\x1b[38;5;215m"
                } else {
                    "\x1b[38;5;252m"
                };
                let ln = format!(
                    "#{:<2} {:>11} {:>4} {} [{}]",
                    i + 1,
                    m.price_label(),
                    format_ctx(m.context_length),
                    short_model(&m.id),
                    m.badges()
                );
                right_lines.push((col, pad_to(&ln, inner_r)));
            }
        }
        DashTab::Local => {
            right_lines.push((
                "\x1b[38;5;245m",
                format!(
                    "{} GGUFs ({:.1} GiB) · {} stale partials",
                    st.local_inv.models.len(),
                    st.local_inv.total_unique_gib,
                    st.local_inv.stale_files.len()
                ),
            ));
            right_lines.push(("\x1b[38;5;240m", "─".repeat(inner_r)));
            for m in st.local_inv.models.iter().take(body_rows.saturating_sub(3)) {
                let ln = format!("{:<16} {:>6.2}G  {}", m.role, m.size_gib, m.name);
                right_lines.push(("\x1b[38;5;252m", truncate_chars(&ln, inner_r)));
            }
        }
        DashTab::Swarm => {
            right_lines.push((
                "\x1b[38;5;245m",
                format!(
                    "Hybrid 8-worker plan: {} local slots · {} remote TEE",
                    st.swarm.local_shared_slots, st.swarm.remote_workers
                ),
            ));
            right_lines.push(("\x1b[38;5;240m", "─".repeat(inner_r)));
            for w in &st.swarm.workers {
                let loc = if w.route.is_remote { "TEE" } else { "LOC" };
                let ln = format!(
                    "{:<18} [{loc}] {} ({})",
                    w.worker_id,
                    short_model(&w.route.model.id),
                    w.role
                );
                let col = if w.route.is_remote {
                    "\x1b[38;5;117m"
                } else {
                    "\x1b[38;5;114m"
                };
                right_lines.push((col, truncate_chars(&ln, inner_r)));
            }
        }
        DashTab::Macros => {
            right_lines.push(("\x1b[38;5;245m", format!("Dir: {}", default_macros_dir().display())));
            right_lines.push(("\x1b[38;5;240m", "─".repeat(inner_r)));
            for m in &st.macros {
                right_lines.push((
                    "\x1b[1;33m",
                    format!("[{}] {} ({} steps)", m.hotkey.as_deref().unwrap_or("-"), m.name, m.steps.len()),
                ));
                right_lines.push(("\x1b[38;5;246m", format!("  {}", m.description)));
            }
        }
        DashTab::Cua => {
            right_lines.push(("\x1b[38;5;245m", "Computer-Use Brain Presets".into()));
            right_lines.push(("\x1b[38;5;240m", "─".repeat(inner_r)));
            for b in cua_brain_presets() {
                right_lines.push((
                    "\x1b[1;36m",
                    format!("{} (~{}ms) — {}", b.name, b.approx_latency_ms, b.mode),
                ));
                right_lines.push(("\x1b[38;5;246m", format!("  {}", b.notes)));
            }
        }
    }

    for i in 0..body_rows {
        let row_num = 3 + i;
        let (lc, lt) = left_lines
            .get(i)
            .map(|(c, t)| (*c, t.as_str()))
            .unwrap_or(("", ""));
        let (rc, rt) = right_lines
            .get(i)
            .map(|(c, t)| (*c, t.as_str()))
            .unwrap_or(("", ""));
        out.push_str(&format!(
            "\x1b[{row_num};1H {lc}{}\x1b[0m \x1b[38;5;240m│\x1b[0m {rc}{}\x1b[0m\x1b[K",
            pad_to(lt, inner_l),
            pad_to(rt, inner_r)
        ));
    }

    let status_row = rows.saturating_sub(1);
    out.push_str(&format!(
        "\x1b[{status_row};1H\x1b[48;5;235m\x1b[38;5;250m {}\x1b[0m\x1b[K",
        truncate_chars(&st.status, cols.saturating_sub(2))
    ));
    out.push_str(&format!(
        "\x1b[{rows};1H\x1b[38;5;245m Prometheus-RS Unified Command Center · /tmp/prom_osd.json\x1b[K\x1b[?2026l"
    ));
    out
}

pub async fn run_dash(client: &LlmClient) -> Result<DashAction> {
    let vram_mb = detect_vram_mb();
    let local_server_model = client.probe_server_model("http://127.0.0.1:8080/v1").await;
    let mut st = DashState {
        vram_mb,
        api_key: resolve_remote_api_key(),
        preferred_remote: load_preferred_remote_model(),
        local_server_model,
        remote_models: load_ranked_remote_models(&default_remote_cache_path()),
        local_inv: scan_local_models(&default_model_roots()),
        swarm: plan_swarm_mix(
            "Parallel coding, cyber, finance & Dory swarm",
            &[Lane::Dory, Lane::Coding, Lane::Cyber, Lane::Finance],
            OnlineMode::Hybrid,
            vram_mb,
            8,
        ),
        macros: load_macros(&default_macros_dir()),
        cua_caps: detect_capabilities(),
        tab: DashTab::Remote,
        cursor: 0,
        status: "Ready. Press [l] for Live Online, [o] for Live Offline, [s] to sync NanoGPT.".into(),
        dirty: true,
        exit_action: None,
    };

    let _guard = TermRawGuard::enter(true);
    let mut stdout = std::io::stdout();
    let _ = write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J");
    let _ = stdout.flush();

    let mut last_size = query_winsize();
    while st.exit_action.is_none() {
        let cur_size = query_winsize();
        if cur_size != last_size {
            last_size = cur_size;
            let _ = write!(stdout, "\x1b[2J");
            st.dirty = true;
        }
        if st.dirty {
            st.dirty = false;
            let frame = render_dash(&st, last_size.0, last_size.1);
            let _ = stdout.write_all(frame.as_bytes());
            let _ = stdout.flush();
        }
        let raw = drain_stdin_poll(50);
        for key in parse_keys(&raw) {
            match key {
                Key::Char('q') | Key::Char('Q') | Key::Esc | Key::CtrlC | Key::CtrlD => {
                    st.exit_action = Some(DashAction::Quit);
                    break;
                }
                Key::Tab => {
                    st.tab = st.tab.next();
                    st.dirty = true;
                }
                Key::BackTab => {
                    st.tab = st.tab.prev();
                    st.dirty = true;
                }
                Key::F(1) | Key::Char('1') => {
                    st.tab = DashTab::Remote;
                    st.dirty = true;
                }
                Key::F(2) | Key::Char('2') => {
                    st.tab = DashTab::Local;
                    st.dirty = true;
                }
                Key::F(3) | Key::Char('3') => {
                    st.tab = DashTab::Swarm;
                    st.dirty = true;
                }
                Key::F(4) | Key::Char('4') => {
                    st.tab = DashTab::Macros;
                    st.dirty = true;
                }
                Key::F(5) | Key::Char('5') => {
                    st.tab = DashTab::Cua;
                    st.dirty = true;
                }
                Key::Up | Key::Char('k') => {
                    st.cursor = st.cursor.saturating_sub(1);
                    st.dirty = true;
                }
                Key::Down | Key::Char('j') => {
                    let max_i = st.remote_models.len().saturating_sub(1);
                    st.cursor = (st.cursor + 1).min(max_i);
                    st.dirty = true;
                }
                Key::PageUp | Key::Char('g') => {
                    st.cursor = st.cursor.saturating_sub(if key == Key::PageUp { 10 } else { st.cursor });
                    st.dirty = true;
                }
                Key::PageDown | Key::Char('G') => {
                    let max_i = st.remote_models.len().saturating_sub(1);
                    st.cursor = if key == Key::PageDown { (st.cursor + 10).min(max_i) } else { max_i };
                    st.dirty = true;
                }
                Key::Char('l') | Key::Char('L') => {
                    st.exit_action = Some(DashAction::LaunchLive {
                        mode: OnlineMode::Online,
                        remote_model: None,
                    });
                    break;
                }
                Key::Char('o') | Key::Char('O') => {
                    st.exit_action = Some(DashAction::LaunchLive {
                        mode: OnlineMode::Offline,
                        remote_model: None,
                    });
                    break;
                }
                Key::Enter => {
                    let picked = if st.tab == DashTab::Remote {
                        st.remote_models.get(st.cursor).map(|m| m.id.clone())
                    } else {
                        None
                    };
                    st.exit_action = Some(DashAction::LaunchLive {
                        mode: OnlineMode::Online,
                        remote_model: picked,
                    });
                    break;
                }
                Key::Char('s') | Key::Char('S') => {
                    let base = resolve_remote_base_url();
                    st.status = "Syncing NanoGPT /models...".into();
                    let frame = render_dash(&st, last_size.0, last_size.1);
                    let _ = stdout.write_all(frame.as_bytes());
                    let _ = stdout.flush();
                    match client
                        .fetch_nanogpt_models(&base, st.api_key.as_deref(), "tee", false, 40, true)
                        .await
                    {
                        Ok(models) => {
                            st.status = format!("Synced {} price-ranked NanoGPT models.", models.len());
                            st.remote_models = models;
                            st.cursor = 0;
                            st.tab = DashTab::Remote;
                        }
                        Err(e) => st.status = format!("Sync error: {e}"),
                    }
                    st.dirty = true;
                }
                Key::Char('r') | Key::Char('R') => {
                    st.local_inv = scan_local_models(&default_model_roots());
                    st.status = format!("Rescanned {} local GGUFs.", st.local_inv.models.len());
                    st.tab = DashTab::Local;
                    st.dirty = true;
                }
                _ => {}
            }
        }
    }

    let _ = write!(stdout, "\x1b[?1049l\x1b[?25h\x1b[0m");
    let _ = stdout.flush();
    Ok(st.exit_action.unwrap_or(DashAction::Quit))
}
