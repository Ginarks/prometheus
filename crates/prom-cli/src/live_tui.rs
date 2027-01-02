//! Flagship extendable multi-window live TUI for `prom live`.
//!
//! Features:
//! - 4 dynamic layouts (`Alt+L` / `/layout <split|focus|wide|quad>`):
//!     * `Split`: resizable Main (left) + tabbed Inspector (right)
//!     * `Focus`: 100% Main zoom (`Alt+Z` / `<Space>z`)
//!     * `Wide`: 3-column multi-window (Main | Workers | Inspector)
//!     * `Quad`: 2×2 cockpit (Main | Workers / Plan+Events | Inspector)
//! - Resizable split (`Alt+-` / `Alt+=` / `/split <25..80>`) & collapsible side/bottom strip
//!   (`Alt+\` / `/panel toggle`, `<Space>b` / `/bottom`).
//! - 8 Inspector tabs (`Tab` / `F1-F4` / `/tab <name>`):
//!   `Workers`, `Models`, `Plan`, `Files`, `Macros`, `Sessions`, `CUA`, `Events`.
//! - Legacy Vim/Emacs parity: auto-reads `"keymap": "vim"` from `~/.gintools/data/settings.json`,
//!   `Alt+P`/`Ctrl+G`/`<Space><Space>` fuzzy Command Palette, `Alt+1..4`/`<Space>1..4` action chips,
//!   `:` Ex commands, `/` `?` find (`n`/`N`), `C-z`/`C-_`/`u` undo, `C-k`/`C-y` kill/yank, `M-CR`
//!   newline, `Tab` smart completion, `@file#L10-L40` auto-expansion, pinned files, persistent
//!   sessions (`/save`, `/resume`, auto-save on quit), `/plan`/`/do`/`/exec`, `/thoughts`, `/verbose`,
//!   `/doctor`, `/diff`, `/compact`, `/new`, `/reset`, `/bg`, `/cat`, `/open`, and detached `/view`.

use std::collections::BTreeMap;

#[path = "live_tui_cmds.rs"]
mod cmds;
#[path = "live_tui_render.rs"]
mod render;
#[path = "live_tui_vim.rs"]
mod vim;

use cmds::*;
use render::*;
use vim::*;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use prom_agent::{
    AgentEvent, AgentRuntime, ApprovalRequest, ChatMessage, LlmClient, LlmEndpoint,
    lsp::collect_workspace_diagnostics, lsp::suggest_targeted_test_cmd, mcp::McpRegistry,
};
use prom_core::{
    AutonomyMode, FgLockGuard, Lane, MacroSpec, MacroStep, ManagedLlamaServer, MoEOffloadPrefer,
    OnlineMode, PlanStatus, PlanStep, PromSettings, ReasoningEffort, RemoteModelEntry,
    SandboxMode, SessionRecord, SessionSummary, Tier, ToolboxKit, UndoStack, VpnMode,
    audit_test_weakening, build_bwrap_args, build_container_args, build_llama_server_launch,
    build_pagerank_repomap, default_data_dir, default_kv_cache_dir, default_macros_dir,
    default_model_roots, default_remote_cache_path, default_sessions_dir,
    default_undo_journal_path, detect_gpu_backend, detect_vram_mb, expand_at_files,
    extract_img_refs, find_remote_model, is_bwrap_available, is_container_available,
    kg_probe_topic, list_sessions, load_cached_passphrase, load_macros, load_prom_settings,
    load_ranked_remote_models, load_session, new_session_id, pick_best_remote_model,
    prom_settings_path, prometheus_config_dir, read_file_slice, read_power_snapshot,
    resolve_vault_remote, resolve_vpn_mode, route_request, save_prom_settings, save_session,
    scan_local_models, sync_remote_vault, unix_now_secs, write_state_md,
};
use prom_cua::{
    CuaAction, CuaSafetyPolicy, OsdStatus, UiAction, UiIpcServer, UiNode, UiNodeKind, UiSnapshot,
    default_ui_socket_path, detect_capabilities, execute_cua_action, now_unix_ms, push_osd_toast,
    query_hyprland_windows, spawn_detached_terminal, write_osd_status, write_ui_snapshot,
};
use prom_3d::{delete_kitty_image, emit_kitty_rgb_at, parse_glb, supports_kitty};
use prom_render::{HeadlessRenderer, RenderOptions, inspect_png_meta, stitch_png_side_by_side};
use tokio::sync::{mpsc, watch};

use crate::keybinds::{
    CompletionCandidate, InputMode, KeybindRegistry, PaletteItem, build_palette_items,
    common_completion_prefix, contextual_action_chips, extract_comp_context, filter_palette,
    load_vim_preference, translate_ex_command,
};
use crate::live_cmds::{
    format_audio_sources_summary, format_help_text, list_audio_sources, load_saved_voice_source,
    probe_audio_source, record_and_transcribe_voice, render_inline_png_summary, run_3d_cmd,
    run_codemap_cmd, run_commit_cmd, run_forget_cmd, run_heartbeat_cmd, run_inventory_cmd,
    run_mcp_cmd, run_note_cmd, run_power_cmd, run_prior_art_async, run_prior_art_cmd,
    run_recall_cmd, run_remember_cmd, run_speak_cmd, run_stone_cmd, run_teach_kg_cmd,
    run_tutor_cmd, run_vault_cmd, run_vpn_cmd, run_worktree_cmd, run_harness_benchmark,
    save_voice_engine, save_voice_lang, select_audio_source, setup_whisper_model,
    voice_status_summary,
};
use crate::tui_theme::{
    Key, TermRawGuard, drain_stdin_poll, format_ctx, pad_to, parse_keys, pill_badge, pill_cua,
    pill_mode, query_winsize, short_model, truncate_chars, wrap_text,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LayoutMode {
    Split,
    Focus,
    Wide,
    Quad,
}

impl LayoutMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "focus" | "zoom" | "single" | "full" => LayoutMode::Focus,
            "wide" | "3" | "3col" | "triple" => LayoutMode::Wide,
            "quad" | "grid" | "2x2" | "cockpit" => LayoutMode::Quad,
            _ => LayoutMode::Split,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            LayoutMode::Split => "split",
            LayoutMode::Focus => "focus",
            LayoutMode::Wide => "wide",
            LayoutMode::Quad => "quad",
        }
    }

    fn next(self) -> Self {
        match self {
            LayoutMode::Split => LayoutMode::Wide,
            LayoutMode::Wide => LayoutMode::Quad,
            LayoutMode::Quad => LayoutMode::Focus,
            LayoutMode::Focus => LayoutMode::Split,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Workers,
    Models,
    Plan,
    Files,
    Macros,
    Sessions,
    Cua,
    Events,
}

impl RightTab {
    fn next(self) -> Self {
        match self {
            RightTab::Workers => RightTab::Models,
            RightTab::Models => RightTab::Plan,
            RightTab::Plan => RightTab::Files,
            RightTab::Files => RightTab::Macros,
            RightTab::Macros => RightTab::Sessions,
            RightTab::Sessions => RightTab::Cua,
            RightTab::Cua => RightTab::Events,
            RightTab::Events => RightTab::Workers,
        }
    }

    fn prev(self) -> Self {
        match self {
            RightTab::Workers => RightTab::Events,
            RightTab::Models => RightTab::Workers,
            RightTab::Plan => RightTab::Models,
            RightTab::Files => RightTab::Plan,
            RightTab::Macros => RightTab::Files,
            RightTab::Sessions => RightTab::Macros,
            RightTab::Cua => RightTab::Sessions,
            RightTab::Events => RightTab::Cua,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FocusPane {
    Left,
    Right,
}

#[derive(Clone)]
struct MainEntry {
    role: &'static str, // "user" | "assistant" | "tool" | "sys" | "err"
    text: String,
    thinking: String,
}

#[derive(Clone)]
struct WorkerSlot {
    id: usize,
    model: String,
    badge: &'static str,
    price: String,
    prompt_preview: String,
    output: String,
    status: String,
    tok_per_s: f64,
}

enum UiMsg {
    MainEvent(AgentEvent),
    MainDone {
        msgs: Vec<ChatMessage>,
        vars: BTreeMap<String, String>,
        undo: UndoStack,
        files_modified: Vec<String>,
        elapsed_ms: f64,
        tok_per_s: f64,
        cancelled: bool,
        err: Option<String>,
    },
    WorkerEvent {
        id: usize,
        ev: AgentEvent,
    },
    WorkerDone {
        id: usize,
        elapsed_ms: f64,
        tok_per_s: f64,
        err: Option<String>,
    },
    CatalogSynced {
        models: Vec<RemoteModelEntry>,
        err: Option<String>,
    },
    BalanceFetched(Result<String, String>),
    ImageGenerated {
        out_path: String,
        model: String,
        err: Option<String>,
    },
    VoiceTranscribed(Result<String, String>),
    McpConnected(Arc<McpRegistry>, Vec<String>),
    ApprovalPrompt(ApprovalRequest),
    CmdDone {
        label: String,
        output: String,
        ok: bool,
    },
    Compacted {
        dropped: usize,
        summary: String,
    },
}

pub struct LiveTuiConfig {
    pub lane: Lane,
    pub tier: Tier,
    pub mode: OnlineMode,
    pub local_base_url: String,
    pub main_endpoint: LlmEndpoint,
    pub worker_endpoint: LlmEndpoint,
    pub api_key: Option<String>,
    pub max_steps: usize,
    pub cua_policy: CuaSafetyPolicy,
    pub osd_enabled: bool,
    pub initial_layout: LayoutMode,
    pub resume_id: Option<String>,
}

struct AppState {
    mode: OnlineMode,
    lane: Lane,
    tier: Tier,
    local_base_url: String,
    main_ep: LlmEndpoint,
    worker_ep: LlmEndpoint,
    api_key: Option<String>,
    max_steps: usize,
    cua_policy: CuaSafetyPolicy,
    osd_enabled: bool,

    session_id: String,
    session_title: String,
    created_ts: u64,
    cwd: PathBuf,
    msgs: Vec<ChatMessage>,
    persisted_vars: BTreeMap<String, String>,
    pins: Vec<String>,
    plan: Vec<PlanStep>,
    transcript: Vec<MainEntry>,
    main_streaming: bool,
    main_tok_s: f64,
    main_ttft_ms: f64,
    main_scroll: usize,
    cancel_tx: Option<watch::Sender<bool>>,

    layout: LayoutMode,
    prev_layout: LayoutMode,
    split_pct: usize,
    show_bottom_strip: bool,
    show_thoughts: bool,
    verbose_tools: bool,
    sandbox_bwrap: bool,
    sandbox_mode: SandboxMode,
    auto_test: bool,
    incognito: bool,
    autonomy: AutonomyMode,
    reasoning: ReasoningEffort,
    toolbox: ToolboxKit,
    teach_lens: String,
    teach_session: Option<(String, usize)>,
    balance_label: String,
    kitty_inline_preview: Option<(String, u32, u32, Vec<u8>)>,
    undo: UndoStack,
    tab: RightTab,

    workers: Vec<WorkerSlot>,
    next_worker_id: usize,
    models: Vec<RemoteModelEntry>,
    model_filter: String,
    model_cursor: usize,
    workers_cursor: usize,
    plan_cursor: usize,
    files_cursor: usize,
    macros_cursor: usize,
    sessions_cursor: usize,
    cua_cursor: usize,
    events_cursor: usize,
    pane_focus: FocusPane,
    macros: Vec<MacroSpec>,
    sessions: Vec<SessionSummary>,
    cua_log: Vec<String>,
    events: Vec<String>,
    windows_snapshot: Vec<String>,

    input: String,
    cursor_char: usize,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    kill_ring: String,
    history: Vec<String>,
    history_idx: Option<usize>,

    vim_enabled: bool,
    input_mode: InputMode,
    pending_normal: Option<char>,
    count_prefix: Option<usize>,
    last_char_find: Option<(char, char)>,
    keybinds: KeybindRegistry,
    ex_buf: String,
    ex_cursor: usize,
    find_buf: String,
    find_query: String,
    find_backward: bool,
    rev_search_buf: String,
    saved_draft: String,
    palette_items: Vec<PaletteItem>,
    palette_query: String,
    palette_cursor: usize,
    completions: Vec<CompletionCandidate>,
    completion_idx: usize,
    comp_open: bool,
    comp_replace_len: usize,
    comp_selected: bool,

    status_toast: String,
    last_ctrl_c: Option<Instant>,
    spinner_tick: usize,
    full_dirty: bool,
    input_dirty: bool,
    quit: bool,
    mcp: Option<Arc<McpRegistry>>,
    last_modified: Vec<String>,
    pending_approval: Option<ApprovalRequest>,
    vpn_mode: VpnMode,
    prefer_moe: MoEOffloadPrefer,
    managed_server: Option<ManagedLlamaServer>,
    viewer_file: Option<(String, Vec<String>)>,
    buf_cursor_active: bool,
    buf_cur_line: usize,
    buf_cur_col: usize,
    sel_anchor: Option<(usize, usize)>,
    ui_shared: Option<Arc<std::sync::Mutex<UiSnapshot>>>,
}

impl AppState {
    fn new(cfg: LiveTuiConfig) -> Self {
        let models = load_ranked_remote_models(&default_remote_cache_path());
        let macros = load_macros(&default_macros_dir());
        let sessions = list_sessions(&default_sessions_dir(), true);
        let vim_enabled = load_vim_preference();
        let saved_settings = load_prom_settings();
        let palette_items = build_palette_items(&models, &macros);
        let keybinds = KeybindRegistry::load();
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let now = unix_now_secs();
        let init_layout = if cfg.initial_layout != LayoutMode::Split {
            cfg.initial_layout
        } else {
            LayoutMode::parse(&saved_settings.layout)
        };
        let mut main_ep = cfg.main_endpoint;
        main_ep.reasoning_effort = saved_settings.reasoning.api_value().map(str::to_string);
        let history = load_persistent_history();
        let mut sys_rt = AgentRuntime::new(cfg.cua_policy);
        sys_rt.cwd = cwd.clone();
        let init_sys_prompt = sys_rt.build_immutable_system_prompt("chat");
        let mut s = Self {
            mode: cfg.mode,
            lane: cfg.lane,
            tier: cfg.tier,
            local_base_url: cfg.local_base_url,
            main_ep,
            worker_ep: cfg.worker_endpoint,
            api_key: cfg.api_key,
            max_steps: cfg.max_steps,
            cua_policy: cfg.cua_policy,
            osd_enabled: cfg.osd_enabled && saved_settings.osd_enabled,
            session_id: new_session_id(),
            session_title: "live".to_string(),
            created_ts: now,
            cwd,
            msgs: vec![ChatMessage::text("system", init_sys_prompt)],
            persisted_vars: BTreeMap::new(),
            pins: Vec::new(),
            plan: Vec::new(),
            transcript: Vec::new(),
            main_streaming: false,
            main_tok_s: 0.0,
            main_ttft_ms: 0.0,
            main_scroll: 0,
            cancel_tx: None,
            layout: init_layout,
            prev_layout: LayoutMode::Split,
            split_pct: saved_settings.split_pct.clamp(25, 80),
            show_bottom_strip: true,
            show_thoughts: saved_settings.show_thoughts,
            verbose_tools: saved_settings.verbose_tools,
            sandbox_bwrap: saved_settings.sandbox_bwrap,
            sandbox_mode: if saved_settings.sandbox_mode != SandboxMode::Off {
                saved_settings.sandbox_mode
            } else if saved_settings.sandbox_bwrap {
                SandboxMode::Bwrap
            } else {
                SandboxMode::Off
            },
            auto_test: saved_settings.auto_test,
            incognito: false,
            autonomy: saved_settings.autonomy,
            reasoning: saved_settings.reasoning,
            toolbox: saved_settings.toolbox,
            teach_lens: "off".to_string(),
            teach_session: None,
            balance_label: String::new(),
            kitty_inline_preview: None,
            undo: UndoStack::load_from_file(&default_undo_journal_path()),
            tab: if !models.is_empty() {
                RightTab::Workers
            } else {
                RightTab::Models
            },
            workers: Vec::new(),
            next_worker_id: 1,
            models,
            model_filter: String::new(),
            model_cursor: 0,
            workers_cursor: 0,
            plan_cursor: 0,
            files_cursor: 0,
            macros_cursor: 0,
            sessions_cursor: 0,
            cua_cursor: 0,
            events_cursor: 0,
            pane_focus: FocusPane::Left,
            macros,
            sessions,
            cua_log: Vec::new(),
            events: Vec::new(),
            windows_snapshot: Vec::new(),
            input: String::new(),
            cursor_char: 0,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            kill_ring: String::new(),
            history,
            history_idx: None,
            vim_enabled,
            input_mode: InputMode::Insert,
            pending_normal: None,
            count_prefix: None,
            last_char_find: None,
            keybinds,
            ex_buf: String::new(),
            ex_cursor: 0,
            find_buf: String::new(),
            find_query: String::new(),
            find_backward: false,
            rev_search_buf: String::new(),
            saved_draft: String::new(),
            palette_items,
            palette_query: String::new(),
            palette_cursor: 0,
            completions: Vec::new(),
            completion_idx: 0,
            comp_open: false,
            comp_replace_len: 0,
            comp_selected: false,
            status_toast: if vim_enabled {
                "VIM · Alt+P/Ctrl+G/<SPC><SPC> pal · Esc+hjkl/arrows browse · v/V sel · :help"
            } else {
                "Alt+P pal · Alt+L lay · Ctrl+R hist · PgUp browse · /vim on · /help"
            }
            .into(),
            last_ctrl_c: None,
            spinner_tick: 0,
            full_dirty: true,
            input_dirty: false,
            quit: false,
            mcp: None,
            last_modified: Vec::new(),
            pending_approval: None,
            vpn_mode: if saved_settings.vpn_mode != "off" {
                VpnMode::parse(&saved_settings.vpn_mode)
            } else {
                resolve_vpn_mode()
            },
            prefer_moe: MoEOffloadPrefer::parse(&saved_settings.prefer_moe),
            managed_server: None,
            viewer_file: None,
            buf_cursor_active: false,
            buf_cur_line: 0,
            buf_cur_col: 0,
            sel_anchor: None,
            ui_shared: None,
        };
        s.main_ep = s.apply_ep_policies(s.main_ep.clone());
        s.worker_ep = s.apply_ep_policies(s.worker_ep.clone());
        s.log_event(format!(
            "boot mode={} main={} keymap={}",
            s.mode.as_str(),
            short_model(&s.main_ep.model),
            if s.vim_enabled { "vim" } else { "std" }
        ));
        if let Some(res_id) = cfg.resume_id.as_deref() {
            if let Err(e) = s.apply_resume(res_id) {
                s.transcript.push(MainEntry {
                    role: "err",
                    text: format!("resume failed: {e}"),
                    thinking: String::new(),
                });
            }
        } else {
            s.transcript.push(MainEntry {
                role: "sys",
                text: format!(
                    "Main: {} [{}] | Worker: {} [{}] | layout={} | {} NanoGPT | {} sessions | keymap={}",
                    s.main_ep.model,
                    s.main_ep.privacy_badge(),
                    s.worker_ep.model,
                    s.worker_ep.privacy_badge(),
                    s.layout.as_str(),
                    s.models.len(),
                    s.sessions.len(),
                    if s.vim_enabled { "vim" } else { "standard" }
                ),
                thinking: String::new(),
            });
        }
        s.push_osd("Idle");
        s
    }

    fn log_event(&mut self, msg: impl Into<String>) {
        self.events.push(msg.into());
        if self.events.len() > 80 {
            self.events.remove(0);
        }
    }

    fn persist_ui_settings(&self) {
        if self.incognito {
            return;
        }
        let s = PromSettings {
            layout: self.layout.as_str().to_string(),
            split_pct: self.split_pct,
            show_thoughts: self.show_thoughts,
            verbose_tools: self.verbose_tools,
            osd_enabled: self.osd_enabled,
            sandbox_bwrap: self.sandbox_bwrap,
            sandbox_mode: self.sandbox_mode,
            auto_test: self.auto_test,
            autonomy: self.autonomy,
            reasoning: self.reasoning,
            toolbox: self.toolbox,
            prefer_moe: self.prefer_moe.as_str().to_string(),
            vpn_mode: self.vpn_mode.as_str().to_string(),
        };
        let _ = save_prom_settings(&s);
    }

    fn save_current_session(&mut self, title_override: Option<&str>) -> Result<PathBuf> {
        if self.incognito {
            anyhow::bail!("incognito mode skips saving sessions to disk");
        }
        if let Some(t) = title_override.map(str::trim).filter(|s| !s.is_empty()) {
            self.session_title = t.to_string();
        } else if self.session_title == "live"
            && let Some(first_u) = self.transcript.iter().find(|e| e.role == "user")
        {
            self.session_title = truncate_chars(&first_u.text, 40);
        }
        let messages: Vec<serde_json::Value> = self
            .msgs
            .iter()
            .filter_map(|m| serde_json::to_value(m).ok())
            .collect();
        let rec = SessionRecord {
            id: self.session_id.clone(),
            title: self.session_title.clone(),
            created_ts: self.created_ts,
            updated_ts: unix_now_secs(),
            mode: self.mode.as_str().to_string(),
            model: self.main_ep.model.clone(),
            cwd: self.cwd.display().to_string(),
            vars: self.persisted_vars.clone(),
            pins: self.pins.clone(),
            plan: self.plan.clone(),
            messages,
        };
        let path = save_session(&default_sessions_dir(), &rec)?;
        self.sessions = list_sessions(&default_sessions_dir(), true);
        self.log_event(format!("saved session {}", self.session_id));
        Ok(path)
    }

    fn apply_resume(&mut self, id_or_latest: &str) -> Result<()> {
        let rec = load_session(&default_sessions_dir(), id_or_latest)?;
        self.session_id = rec.id.clone();
        self.session_title = rec.title.clone();
        self.created_ts = rec.created_ts;
        self.persisted_vars = rec.vars;
        self.pins = rec.pins;
        self.plan = rec.plan;
        if !rec.cwd.is_empty() && PathBuf::from(&rec.cwd).is_dir() {
            self.cwd = PathBuf::from(&rec.cwd);
        }
        let restored: Vec<ChatMessage> = rec
            .messages
            .into_iter()
            .filter_map(|v| serde_json::from_value(v).ok())
            .collect();
        if !restored.is_empty() {
            self.msgs = restored;
        }
        self.transcript.clear();
        self.transcript.push(MainEntry {
            role: "sys",
            text: format!(
                "Resumed '{}' ({}, {} msgs, {} pins, {} plan steps).",
                self.session_title,
                self.session_id,
                self.msgs.len(),
                self.pins.len(),
                self.plan.len()
            ),
            thinking: String::new(),
        });
        for m in &self.msgs {
            if let Some(txt) = m.content.as_ref().and_then(|v| v.as_str()) {
                match m.role.as_str() {
                    "user" => self.transcript.push(MainEntry { role: "user", text: txt.into(), thinking: String::new() }),
                    "assistant" if !txt.is_empty() => self.transcript.push(MainEntry { role: "assistant", text: txt.into(), thinking: String::new() }),
                    _ => {}
                }
            }
        }
        self.log_event(format!("resumed {}", self.session_id));
        self.full_dirty = true;
        Ok(())
    }

    fn refresh_palette(&mut self) {
        self.palette_items = build_palette_items(&self.models, &self.macros);
    }

    fn push_undo(&mut self) {
        if self.undo_stack.last().map(String::as_str) != Some(self.input.as_str()) {
            self.undo_stack.push(self.input.clone());
            self.redo_stack.clear();
            if self.undo_stack.len() > 64 {
                self.undo_stack.remove(0);
            }
        }
    }

    fn undo_input(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.input.clone());
            self.cursor_char = prev.chars().count();
            self.input = prev;
            self.input_dirty = true;
            self.toast("Undid last prompt edit.", false);
        }
    }

    fn redo_input(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.input.clone());
            self.cursor_char = next.chars().count();
            self.input = next;
            self.input_dirty = true;
            self.toast("Redid prompt edit.", false);
        }
    }

    fn byte_index_at_char(&self, char_idx: usize) -> usize {
        self.input
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.input.len())
    }

    fn insert_char(&mut self, ch: char) {
        let bi = self.byte_index_at_char(self.cursor_char);
        self.input.insert(bi, ch);
        self.cursor_char += 1;
        self.input_dirty = true;
    }

    fn delete_back(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let end = self.byte_index_at_char(self.cursor_char);
        let start = self.byte_index_at_char(self.cursor_char - 1);
        self.input.drain(start..end);
        self.cursor_char -= 1;
        self.input_dirty = true;
    }

    fn delete_forward(&mut self) {
        if self.cursor_char >= self.input.chars().count() {
            return;
        }
        let start = self.byte_index_at_char(self.cursor_char);
        let end = self.byte_index_at_char(self.cursor_char + 1);
        self.input.drain(start..end);
        self.input_dirty = true;
    }

    fn delete_word_back(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut i = self.cursor_char;
        while i > 0 && chars[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_whitespace() {
            i -= 1;
        }
        let start = self.byte_index_at_char(i);
        let end = self.byte_index_at_char(self.cursor_char);
        self.input.drain(start..end);
        self.cursor_char = i;
        self.input_dirty = true;
    }

    fn delete_word_forward(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let start_c = self.cursor_char.min(chars.len());
        let mut end_c = start_c;
        while end_c < chars.len() && chars[end_c].is_whitespace() {
            end_c += 1;
        }
        while end_c < chars.len() && !chars[end_c].is_whitespace() {
            end_c += 1;
        }
        if end_c > start_c {
            self.push_undo();
            let s = self.byte_index_at_char(start_c);
            let e = self.byte_index_at_char(end_c);
            self.kill_ring = self.input[s..e].to_string();
            self.input.drain(s..e);
            self.input_dirty = true;
        }
    }

    fn word_left(&mut self) {
        self.move_input_word_left(true);
    }

    fn word_right(&mut self) {
        self.move_input_word_right(true);
    }

    fn move_input_word_left(&mut self, big_word: bool) {
        let chars: Vec<char> = self.input.chars().collect();
        let mut i = self.cursor_char.min(chars.len());
        while i > 0 && chars[i - 1].is_whitespace() {
            i -= 1;
        }
        if i > 0 {
            let cls = if big_word { 1 } else { vim_char_class(chars[i - 1]) };
            while i > 0 && (if big_word { !chars[i - 1].is_whitespace() } else { vim_char_class(chars[i - 1]) == cls }) {
                i -= 1;
            }
        }
        self.cursor_char = i;
        self.input_dirty = true;
    }

    fn move_input_word_right(&mut self, big_word: bool) {
        let chars: Vec<char> = self.input.chars().collect();
        let mut i = self.cursor_char.min(chars.len());
        if i < chars.len() && !chars[i].is_whitespace() {
            let cls = if big_word { 1 } else { vim_char_class(chars[i]) };
            while i < chars.len() && (if big_word { !chars[i].is_whitespace() } else { vim_char_class(chars[i]) == cls }) {
                i += 1;
            }
        }
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        self.cursor_char = i;
        self.input_dirty = true;
    }

    fn move_input_word_end(&mut self, big_word: bool) {
        let chars: Vec<char> = self.input.chars().collect();
        if chars.is_empty() {
            return;
        }
        let mut i = (self.cursor_char + 1).min(chars.len());
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i < chars.len() {
            let cls = if big_word { 1 } else { vim_char_class(chars[i]) };
            while i + 1 < chars.len() && (if big_word { !chars[i + 1].is_whitespace() } else { vim_char_class(chars[i + 1]) == cls }) {
                i += 1;
            }
        }
        self.cursor_char = i.min(chars.len().saturating_sub(1));
        self.input_dirty = true;
    }

    fn current_input_line_bounds(&self) -> (usize, usize) {
        let chars: Vec<char> = self.input.chars().collect();
        let cur = self.cursor_char.min(chars.len());
        let mut start = cur;
        while start > 0 && chars[start - 1] != '\n' {
            start -= 1;
        }
        let mut end = cur;
        while end < chars.len() && chars[end] != '\n' {
            end += 1;
        }
        (start, end)
    }

    fn move_input_vertical(&mut self, delta: isize) -> bool {
        let chars: Vec<char> = self.input.chars().collect();
        let cur = self.cursor_char.min(chars.len());
        let lines: Vec<&str> = self.input.split('\n').collect();
        if lines.len() <= 1 {
            return false;
        }
        let mut line_starts = Vec::with_capacity(lines.len());
        let mut acc = 0usize;
        for ln in &lines {
            line_starts.push((acc, ln.chars().count()));
            acc += ln.chars().count() + 1;
        }
        let mut cur_line = 0usize;
        let mut cur_col = 0usize;
        for (idx, &(st_c, len_c)) in line_starts.iter().enumerate() {
            if cur <= st_c + len_c {
                cur_line = idx;
                cur_col = cur.saturating_sub(st_c);
                break;
            }
        }
        let target = cur_line as isize + delta;
        if target < 0 || (target as usize) >= line_starts.len() {
            return false;
        }
        let (tst, tlen) = line_starts[target as usize];
        self.cursor_char = tst + cur_col.min(tlen);
        self.input_dirty = true;
        true
    }

    fn insert_str_at_cursor(&mut self, s: &str) {
        let norm = s.replace("\r\n", "\n").replace('\r', "\n");
        let bi = self.byte_index_at_char(self.cursor_char);
        self.input.insert_str(bi, &norm);
        self.cursor_char += norm.chars().count();
        self.input_dirty = true;
    }

    fn reverse_history_match(&self) -> Option<&str> {
        let q = self.rev_search_buf.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.history.last().map(String::as_str);
        }
        self.history
            .iter()
            .rev()
            .find(|h| h.to_ascii_lowercase().contains(&q))
            .map(String::as_str)
    }

    fn kill_to_end(&mut self) {
        let s = self.byte_index_at_char(self.cursor_char);
        if s < self.input.len() {
            self.push_undo();
            self.kill_ring = self.input[s..].to_string();
            self.input.truncate(s);
            self.input_dirty = true;
        }
    }

    fn yank_kill(&mut self) {
        if !self.kill_ring.is_empty() {
            self.push_undo();
            let bi = self.byte_index_at_char(self.cursor_char);
            let k = self.kill_ring.clone();
            self.input.insert_str(bi, &k);
            self.cursor_char += k.chars().count();
            self.input_dirty = true;
        }
    }

    fn set_input(&mut self, val: String) {
        self.cursor_char = val.chars().count();
        self.input = val;
        self.input_dirty = true;
    }

    fn price_for(&self, ep: &LlmEndpoint) -> String {
        if !ep.is_remote {
            return "local".to_string();
        }
        find_remote_model(&self.models, &ep.model)
            .map(|m| m.price_label())
            .unwrap_or_else(|| "remote".to_string())
    }

    fn active_workers(&self) -> usize {
        self.workers.iter().filter(|w| w.status == "RUN").count()
    }

    fn build_ui_snapshot(&self, activity: &str) -> UiSnapshot {
        let ts_ms = now_unix_ms();
        let clean_act: String = activity.chars().take(120).collect();
        let split_x = ((self.split_pct as u32) * 12).clamp(320, 960);
        let active_tab = format!("{:?}", self.tab);
        UiSnapshot {
            ts_ms,
            surface: "prom-live".into(),
            width: 1280,
            height: 720,
            layout: self.layout.as_str().to_string(),
            model: self.main_ep.model.clone(),
            active_tab: active_tab.clone(),
            activity: clean_act,
            nodes: vec![
                UiNode {
                    id: "pane.main".into(),
                    kind: UiNodeKind::Pane,
                    label: "Main Chat".into(),
                    bounds: [0, 0, split_x, 720],
                    value: Some(format!("entries={}", self.transcript.len())),
                    focused: !self.buf_cursor_active,
                    enabled: true,
                    actions: vec!["focus".into(), "scroll".into()],
                },
                UiNode {
                    id: "pane.inspector".into(),
                    kind: UiNodeKind::Pane,
                    label: active_tab,
                    bounds: [split_x, 0, 1280u32.saturating_sub(split_x), 720],
                    value: Some(format!("workers_active={}", self.active_workers())),
                    focused: self.buf_cursor_active,
                    enabled: true,
                    actions: vec!["focus".into(), "switch_tab".into()],
                },
                UiNode {
                    id: "input.prompt".into(),
                    kind: UiNodeKind::Input,
                    label: "Prompt".into(),
                    bounds: [0, 680, split_x, 40],
                    value: Some(self.input.clone()),
                    focused: true,
                    enabled: true,
                    actions: vec!["set_value".into()],
                },
            ],
        }
    }

    fn push_osd(&self, activity: &str) {
        let ts_ms = now_unix_ms();
        let clean_act: String = activity.chars().take(120).collect();
        write_osd_status(&OsdStatus {
            ts_ms,
            mode: self.mode.as_str().to_string(),
            model: self.main_ep.model.clone(),
            cua_policy: format!("{:?}", self.cua_policy),
            activity: clean_act,
            tok_per_s: self.main_tok_s,
            active_workers: self.active_workers(),
        });
        let snap = self.build_ui_snapshot(activity);
        if let Some(ref shared) = self.ui_shared
            && let Ok(mut g) = shared.lock()
        {
            *g = snap.clone();
        }
        write_ui_snapshot(&snap);
    }

    fn toast(&mut self, msg: impl Into<String>, desktop: bool) {
        let s = msg.into();
        self.status_toast = s.clone();
        self.full_dirty = true;
        if desktop && self.osd_enabled {
            push_osd_toast(&s, 2400);
        }
    }

    fn jump_find(&mut self, query: &str, backward: bool) {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return;
        }
        self.find_query = q.clone();
        self.find_backward = backward;
        if let Some((lbl, vlines)) = &self.viewer_file {
            let start = self.buf_cur_line.min(vlines.len().saturating_sub(1));
            let mut found = None;
            let n = vlines.len();
            for step in 1..=n {
                let idx = if backward { (start + n - step) % n } else { (start + step) % n };
                if vlines[idx].to_ascii_lowercase().contains(&q) {
                    found = Some(idx);
                    break;
                }
            }
            if let Some(idx) = found {
                self.buf_cursor_active = true;
                self.buf_cur_line = idx;
                self.buf_cur_col = vlines[idx].to_ascii_lowercase().find(&q).unwrap_or(0);
                self.toast(format!("Match in {lbl} line {} (n/N jump)", idx + 1), false);
            } else {
                self.toast(format!("Pattern not found: {query}"), false);
            }
            return;
        }
        let disp = build_main_lines(self, 80);
        if disp.is_empty() {
            return;
        }
        let n = disp.len();
        let start = if self.buf_cursor_active {
            self.buf_cur_line.min(n - 1)
        } else if backward {
            n - 1
        } else {
            0
        };
        let mut found = None;
        for step in 1..=n {
            let idx = if backward { (start + n - step) % n } else { (start + step) % n };
            if disp[idx].1.to_ascii_lowercase().contains(&q) {
                found = Some(idx);
                break;
            }
        }
        if let Some(idx) = found {
            self.buf_cursor_active = true;
            self.buf_cur_line = idx;
            self.buf_cur_col = disp[idx].1.to_ascii_lowercase().find(&q).unwrap_or(0);
            self.toast(format!("Match line {} (h/j/k browse, n/N jump)", idx + 1), false);
        } else {
            self.toast(format!("Pattern not found: {query}"), false);
        }
    }

    fn filtered_models(&self) -> Vec<(usize, &RemoteModelEntry)> {
        let needle = self.model_filter.trim().to_ascii_lowercase();
        self.models
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                needle.is_empty()
                    || m.id.to_ascii_lowercase().contains(&needle)
                    || m.name.to_ascii_lowercase().contains(&needle)
                    || m.badges().to_ascii_lowercase().contains(&needle)
            })
            .collect()
    }

    fn apply_ep_policies(&self, mut ep: LlmEndpoint) -> LlmEndpoint {
        if ep.is_remote {
            ep = ep.with_vpn(self.vpn_mode);
        } else {
            ep.vpn_mode = self.vpn_mode;
        }
        ep.reasoning_effort = self.reasoning.api_value().map(str::to_string);
        ep
    }

    fn resolve_endpoint_spec(&self, spec: &str) -> LlmEndpoint {
        let trimmed = spec.trim();
        let ep = if let Some(rank_str) = trimmed.strip_prefix('#')
            && let Ok(rank) = rank_str.parse::<usize>()
            && rank >= 1
            && let Some(m) = self.models.get(rank - 1)
        {
            LlmEndpoint::remote_model(m.id.clone(), self.api_key.clone())
        } else {
            let low = trimmed.to_ascii_lowercase();
            if matches!(low.as_str(), "dory" | "dory-uncensored" | "local") {
                let l = if low == "dory" { Lane::Dory } else { Lane::DoryUncensored };
                let route = route_request(l, self.tier, OnlineMode::Offline, 16_304, 8, false);
                let mut ep = LlmEndpoint::from_route(&route, None);
                ep.base_url = self.local_base_url.clone();
                ep
            } else if let Some(m) = find_remote_model(&self.models, trimmed) {
                LlmEndpoint::remote_model(m.id.clone(), self.api_key.clone())
            } else if trimmed.contains('/') {
                LlmEndpoint::remote_model(trimmed.to_string(), self.api_key.clone())
            } else {
                let l = Lane::parse(trimmed);
                if self.mode == OnlineMode::Offline {
                    let route = route_request(l, self.tier, OnlineMode::Offline, 16_304, 8, false);
                    let mut ep = LlmEndpoint::from_route(&route, None);
                    ep.base_url = self.local_base_url.clone();
                    ep
                } else if let Some(best) = pick_best_remote_model(&self.models, l, self.tier) {
                    LlmEndpoint::remote_model(best.id, self.api_key.clone())
                } else {
                    let route = route_request(l, self.tier, self.mode, 16_304, 8, false);
                    LlmEndpoint::from_route(&route, self.api_key.clone())
                }
            }
        };
        self.apply_ep_policies(ep)
    }
}

pub async fn run_live_tui(cfg: LiveTuiConfig, client: LlmClient) -> Result<()> {
    let _fg_lock = FgLockGuard::enter("prom live");
    let mut st = AppState::new(cfg);
    let ui_shared = Arc::new(std::sync::Mutex::new(st.build_ui_snapshot("boot")));
    st.ui_shared = Some(ui_shared.clone());
    let (ui_ipc_tx, ui_ipc_rx) = std::sync::mpsc::channel::<UiAction>();
    let _ui_ipc_srv = UiIpcServer::bind_with_events(default_ui_socket_path(), ui_shared, Some(ui_ipc_tx)).ok();
    let (tx, mut rx) = mpsc::unbounded_channel::<UiMsg>();
    {
        let cwd_m = st.cwd.clone();
        let tx_m = tx.clone();
        std::thread::spawn(move || {
            let (reg, notes) = McpRegistry::connect_all(&cwd_m);
            if !notes.is_empty() {
                let _ = tx_m.send(UiMsg::McpConnected(Arc::new(reg), notes));
            }
        });
    }
    if !st.incognito {
        let data_dir = default_data_dir();
        let auto_sync = std::fs::read_to_string(data_dir.join("settings.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("vault_auto_sync").and_then(|b| b.as_bool()))
            .unwrap_or(false);
        if auto_sync
            && let Some(remote) = resolve_vault_remote(&data_dir)
            && let Some(pass) = load_cached_passphrase(&data_dir)
        {
            let sess_dir = default_sessions_dir();
            let tx_v = tx.clone();
            std::thread::spawn(move || {
                if let Ok(res) = sync_remote_vault(&remote, &pass, &data_dir, Some(&sess_dir)) {
                    let msg = format!(
                        "Auto-synced vault ({}): +{} mem, +{} notes, +{} sess",
                        res.detail, res.stats.memories_added, res.stats.notes_added, res.stats.sessions_added
                    );
                    let _ = tx_v.send(UiMsg::CmdDone { label: "vault auto-sync".into(), output: msg, ok: true });
                }
            });
        }
    }
    let _guard = TermRawGuard::enter(true);
    let mut stdout = std::io::stdout();
    let _ = write!(stdout, "\x1b[?1049h\x1b[2J");
    let _ = stdout.flush();

    let mut last_size = query_winsize();
    let mut last_spin = Instant::now();
    let full_frame_interval = Duration::from_millis(33);

    let frame = render_frame(&st, last_size.0, last_size.1);
    let _ = stdout.write_all(frame.as_bytes());
    let _ = stdout.flush();
    st.full_dirty = false;
    let mut last_full_paint = Instant::now();

    while !st.quit {
        let mut got_stream_msg = false;
        while let Ok(act) = ui_ipc_rx.try_recv() {
            match act {
                UiAction::Focus { id } => {
                    st.buf_cursor_active = id == "pane.inspector";
                    st.full_dirty = true;
                }
                UiAction::Activate { id } => {
                    let low = id.to_ascii_lowercase();
                    if low.contains("worker") {
                        st.tab = RightTab::Workers;
                    } else if low.contains("model") {
                        st.tab = RightTab::Models;
                    } else if low.contains("plan") {
                        st.tab = RightTab::Plan;
                    } else if low.contains("file") {
                        st.tab = RightTab::Files;
                    } else if low.contains("macro") {
                        st.tab = RightTab::Macros;
                    } else if low.contains("session") {
                        st.tab = RightTab::Sessions;
                    } else if low.contains("cua") {
                        st.tab = RightTab::Cua;
                    } else if low.contains("event") {
                        st.tab = RightTab::Events;
                    }
                    st.full_dirty = true;
                }
                UiAction::SetValue { id, value } if id == "input.prompt" || id == "pane.main" => {
                    st.set_input(value);
                    st.full_dirty = true;
                }
                _ => {}
            }
        }
        while let Ok(msg) = rx.try_recv() {
            got_stream_msg = true;
            match msg {
                UiMsg::MainEvent(ev) => match ev {
                    AgentEvent::Token(tok) => {
                        if let Some(last) = st.transcript.last_mut()
                            && last.role == "assistant"
                        {
                            last.text.push_str(&tok);
                        } else {
                            st.transcript.push(MainEntry { role: "assistant", text: tok, thinking: String::new() });
                        }
                        st.full_dirty = true;
                    }
                    AgentEvent::Thinking(tk) => {
                        if let Some(last) = st.transcript.last_mut()
                            && last.role == "assistant"
                        {
                            last.thinking.push_str(&tk);
                            st.full_dirty = true;
                        }
                    }
                    AgentEvent::ToolStart { name, args } => {
                        let line = format!("{name} {}", truncate_chars(&args, 90));
                        st.transcript.push(MainEntry { role: "tool", text: line.clone(), thinking: String::new() });
                        st.transcript.push(MainEntry { role: "assistant", text: String::new(), thinking: String::new() });
                        st.cua_log.push(line);
                        st.log_event(format!("tool {name}"));
                        st.push_osd(&format!("tool: {name}"));
                        st.full_dirty = true;
                    }
                    AgentEvent::ToolEnd { name, summary } => {
                        st.cua_log.push(format!("✓ {name}: {}", truncate_chars(&summary, 60)));
                        st.full_dirty = true;
                    }
                    AgentEvent::Stats { ttft_ms, tok_per_s, .. } => {
                        st.main_ttft_ms = ttft_ms;
                        st.main_tok_s = tok_per_s;
                        st.full_dirty = true;
                    }
                    AgentEvent::Cancelled => st.toast("Main stream cancelled.", false),
                },
                UiMsg::MainDone { msgs, vars, undo, files_modified, elapsed_ms, tok_per_s, cancelled, err } => {
                    st.msgs = msgs;
                    if !vars.is_empty() {
                        st.persisted_vars = vars;
                    }
                    st.undo = undo;
                    st.main_streaming = false;
                    st.cancel_tx = None;
                    st.main_tok_s = tok_per_s;
                    if !files_modified.is_empty() {
                        st.last_modified = files_modified.clone();
                        if !st.incognito {
                            let _ = st.undo.save_to_file(&default_undo_journal_path());
                            let _ = write_state_md(&st.cwd, &st.session_title, "idle", &st.plan, &st.last_modified);
                        }
                    }
                    if let Some(step) = st.plan.iter_mut().rev().find(|p| p.status == PlanStatus::Running) {
                        step.status = if err.is_some() || cancelled { PlanStatus::Failed } else { PlanStatus::Done };
                    }
                    if let Some(e) = err {
                        st.transcript.push(MainEntry { role: "err", text: format!("[error] {e}"), thinking: String::new() });
                        st.log_event(format!("err: {}", truncate_chars(&e, 60)));
                        st.toast("Main turn failed.", false);
                    } else if cancelled {
                        st.toast("Turn cancelled.", false);
                    } else {
                        st.log_event(format!("done {:.2}s {:.1}t/s", elapsed_ms / 1000.0, tok_per_s));
                        st.toast(format!("Done in {:.2}s ({:.1} tok/s).", elapsed_ms / 1000.0, tok_per_s), false);
                        if !files_modified.is_empty() {
                            let diags = collect_workspace_diagnostics(&st.cwd, &files_modified);
                            let errs: Vec<_> = diags.iter().filter(|d| d.level == "error").collect();
                            if !errs.is_empty() {
                                let msg = errs.iter().take(4).map(|d| format!("{}:{}: {}", d.file, d.line, d.message)).collect::<Vec<_>>().join(" | ");
                                st.log_event(format!("diag errors: {}", truncate_chars(&msg, 70)));
                            }
                        }
                        if st.auto_test
                            && !files_modified.is_empty()
                            && let Some(cmd) = suggest_targeted_test_cmd(&st.cwd, &files_modified)
                        {
                            spawn_shell(tx.clone(), st.cwd.clone(), cmd);
                        }
                    }
                    st.push_osd("Idle");
                    st.full_dirty = true;
                }
                UiMsg::WorkerEvent { id, ev } => {
                    if let Some(w) = st.workers.iter_mut().find(|w| w.id == id) {
                        match ev {
                            AgentEvent::Token(tok) => w.output.push_str(&tok),
                            AgentEvent::Stats { tok_per_s, .. } => w.tok_per_s = tok_per_s,
                            _ => {}
                        }
                        st.full_dirty = true;
                    }
                }
                UiMsg::WorkerDone { id, elapsed_ms, tok_per_s, err } => {
                    let mut toast_msg = None;
                    if let Some(w) = st.workers.iter_mut().find(|w| w.id == id) {
                        w.tok_per_s = tok_per_s;
                        if let Some(e) = err {
                            w.status = "ERR".into();
                            w.output.push_str(&format!("\n[err] {e}"));
                        } else {
                            w.status = "DONE".into();
                        }
                        toast_msg = Some(format!("Worker #{id} {} ({:.1}s, {:.0} t/s).", w.status, elapsed_ms / 1000.0, tok_per_s));
                    }
                    if let Some(m) = toast_msg {
                        st.log_event(m.clone());
                        st.toast(m, false);
                    }
                    st.push_osd("Idle");
                    st.full_dirty = true;
                }
                UiMsg::CatalogSynced { models, err } => {
                    if let Some(e) = err {
                        st.toast(format!("NanoGPT sync failed: {e}"), false);
                    } else {
                        let n = models.len();
                        st.models = models;
                        st.refresh_palette();
                        st.model_cursor = 0;
                        st.tab = RightTab::Models;
                        st.log_event(format!("synced {n} NanoGPT models"));
                        st.toast(format!("Synced {n} price-ranked NanoGPT models."), true);
                    }
                    st.full_dirty = true;
                }
                UiMsg::BalanceFetched(res) => match res {
                    Ok(bal) => {
                        st.balance_label = format!("Bal:{bal}");
                        st.toast(format!("NanoGPT balance: {bal}"), false);
                    }
                    Err(e) => st.toast(format!("Balance error: {e}"), false),
                },
                UiMsg::ImageGenerated { out_path, model, err } => {
                    if let Some(e) = err {
                        st.toast(format!("Image gen failed: {e}"), false);
                    } else {
                        st.persisted_vars.insert("LAST_IMG".into(), out_path.clone());
                        st.transcript.push(MainEntry {
                            role: "sys",
                            text: format!("Generated image ({model}) -> {out_path} ($LAST_IMG updated)"),
                            thinking: String::new(),
                        });
                        st.toast(format!("Image saved -> {out_path}"), true);
                    }
                    st.full_dirty = true;
                }
                UiMsg::VoiceTranscribed(res) => match res {
                    Ok(txt) => {
                        st.set_input(txt);
                        st.toast("Voice transcribed into prompt (press Enter to send).", false);
                    }
                    Err(e) => st.toast(format!("Voice error: {e}"), false),
                },
                UiMsg::McpConnected(reg, notes) => {
                    st.mcp = Some(reg);
                    for n in notes {
                        st.log_event(n);
                    }
                    st.full_dirty = true;
                }
                UiMsg::ApprovalPrompt(req) => {
                    st.toast(format!("Shell approval requested: {} (press y allow / n deny)", req.reason), true);
                    st.pending_approval = Some(req);
                    st.full_dirty = true;
                }
                UiMsg::CmdDone { label, output, ok } => {
                    let tag = if ok { "✓" } else { "✗" };
                    st.log_event(format!("{tag} {}", truncate_chars(&label, 40)));
                    st.transcript.push(MainEntry {
                        role: if ok { "sys" } else { "err" },
                        text: format!("{tag} $ {label}\n{output}"),
                        thinking: String::new(),
                    });
                    st.full_dirty = true;
                }
                UiMsg::Compacted { dropped, summary } => {
                    if st.msgs.len() > 4 {
                        let sys = st.msgs[0].clone();
                        let keep_from = st.msgs.len().saturating_sub(4);
                        let mut next = vec![sys, ChatMessage::text("system", format!("[Compacted summary of {dropped} turns]\n{summary}"))];
                        next.extend(st.msgs[keep_from..].iter().cloned());
                        st.msgs = next;
                        st.transcript.push(MainEntry {
                            role: "sys",
                            text: format!("Compacted {dropped} older turns:\n{summary}"),
                            thinking: String::new(),
                        });
                    }
                    st.toast(format!("Compacted {dropped} turns."), false);
                    st.full_dirty = true;
                }
            }
        }

        let cur_size = query_winsize();
        if cur_size != last_size {
            last_size = cur_size;
            let _ = write!(stdout, "\x1b[2J");
            st.full_dirty = true;
        }

        let wait_ms = if st.main_streaming || st.active_workers() > 0 || got_stream_msg { 8 } else { 25 };
        let raw_bytes = drain_stdin_poll(wait_ms);
        if !raw_bytes.is_empty() {
            for key in parse_keys(&raw_bytes) {
                if st.pending_approval.is_some() {
                    match key {
                        Key::Char('y') | Key::Char('Y') | Key::Enter => {
                            if let Some(req) = st.pending_approval.take() {
                                let _ = req.respond_to.send(true);
                                st.toast("Allowed shell command.", false);
                                st.full_dirty = true;
                            }
                            continue;
                        }
                        Key::Char('n') | Key::Char('N') | Key::Esc => {
                            if let Some(req) = st.pending_approval.take() {
                                let _ = req.respond_to.send(false);
                                st.toast("Denied shell command.", false);
                                st.full_dirty = true;
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                match key {
                    Key::CtrlC => {
                        if let Some(ctx) = &st.cancel_tx {
                            let _ = ctx.send(true);
                            st.toast("Cancelling stream...", false);
                        } else if st.input_mode != InputMode::Insert {
                            st.input_mode = InputMode::Insert;
                            st.pending_normal = None;
                            st.full_dirty = true;
                        } else if let Some(prev) = st.last_ctrl_c && prev.elapsed() < Duration::from_secs(2) {
                            st.quit = true;
                        } else {
                            st.last_ctrl_c = Some(Instant::now());
                            st.toast("Press Ctrl+C again to quit (or /quit / :q).", false);
                        }
                        continue;
                    }
                    Key::CtrlL => { let _ = write!(stdout, "\x1b[2J"); st.full_dirty = true; continue; }
                    Key::F(1) => { st.tab = RightTab::Workers; st.full_dirty = true; continue; }
                    Key::F(2) => { st.tab = RightTab::Models; st.full_dirty = true; continue; }
                    Key::F(3) => { st.tab = RightTab::Plan; st.full_dirty = true; continue; }
                    Key::F(4) => { st.tab = RightTab::Cua; st.full_dirty = true; continue; }
                    Key::F(5) => { run_macro_by_name(&mut st, &client, &tx, "screen-check"); continue; }
                    Key::F(6) => { run_macro_by_name(&mut st, &client, &tx, "dual-scout"); continue; }
                    Key::F(7) => { run_macro_by_name(&mut st, &client, &tx, "world-preview"); continue; }
                    Key::F(8) | Key::Alt('l') => { let nl = st.layout.next(); set_layout(&mut st, nl); continue; }
                    Key::F(9) | Key::Alt('\\') => { handle_command(&mut st, &client, &tx, "/panel toggle"); continue; }
                    Key::Alt('z') => { handle_command(&mut st, &client, &tx, "/zoom"); continue; }
                    Key::Alt('-') => { st.split_pct = st.split_pct.saturating_sub(4).max(25); st.full_dirty = true; continue; }
                    Key::Alt('=') => { st.split_pct = (st.split_pct + 4).min(80); st.full_dirty = true; continue; }
                    Key::Alt('t') => { handle_command(&mut st, &client, &tx, "/thoughts"); continue; }
                    Key::Alt('v') => { handle_command(&mut st, &client, &tx, "/voice"); continue; }
                    Key::Alt('p') | Key::CtrlG => {
                        st.refresh_palette();
                        st.palette_query.clear();
                        st.palette_cursor = 0;
                        st.input_mode = InputMode::Palette;
                        st.full_dirty = true;
                        continue;
                    }
                    Key::Alt('1') => { handle_command(&mut st, &client, &tx, "/1"); continue; }
                    Key::Alt('2') => { handle_command(&mut st, &client, &tx, "/2"); continue; }
                    Key::Alt('3') => { handle_command(&mut st, &client, &tx, "/3"); continue; }
                    Key::Alt('4') => { handle_command(&mut st, &client, &tx, "/4"); continue; }
                    Key::PageUp => {
                        let lines_len = build_main_lines(&st, last_size.0.saturating_sub(4).max(20)).len();
                        if lines_len > 0 {
                            if !st.buf_cursor_active {
                                st.buf_cursor_active = true;
                                st.buf_cur_line = lines_len - 1;
                                st.buf_cur_col = 0;
                            }
                            st.buf_cur_line = st.buf_cur_line.saturating_sub(8);
                            st.full_dirty = true;
                        }
                        continue;
                    }
                    Key::PageDown => {
                        if st.buf_cursor_active {
                            let lines_len = build_main_lines(&st, last_size.0.saturating_sub(4).max(20)).len();
                            if lines_len > 0 {
                                st.buf_cur_line = (st.buf_cur_line + 8).min(lines_len - 1);
                            }
                            st.full_dirty = true;
                        } else {
                            st.main_scroll = st.main_scroll.saturating_sub(8);
                            st.full_dirty = true;
                        }
                        continue;
                    }
                    Key::CtrlUp => { st.main_scroll = st.main_scroll.saturating_add(4); st.full_dirty = true; continue; }
                    Key::CtrlDown => { st.main_scroll = st.main_scroll.saturating_sub(4); st.full_dirty = true; continue; }
                    _ => {}
                }

                match st.input_mode {
                    InputMode::Palette => match key {
                        Key::Esc => { st.input_mode = InputMode::Insert; st.full_dirty = true; }
                        Key::Up | Key::CtrlP => { st.palette_cursor = st.palette_cursor.saturating_sub(1); st.full_dirty = true; }
                        Key::Down | Key::CtrlN => {
                            let mx = filter_palette(&st.palette_items, &st.palette_query).len().saturating_sub(1);
                            st.palette_cursor = (st.palette_cursor + 1).min(mx);
                            st.full_dirty = true;
                        }
                        Key::Backspace => { st.palette_query.pop(); st.palette_cursor = 0; st.full_dirty = true; }
                        Key::CtrlU => { st.palette_query.clear(); st.palette_cursor = 0; st.full_dirty = true; }
                        Key::Enter => {
                            let picked = filter_palette(&st.palette_items, &st.palette_query).get(st.palette_cursor).map(|it| (it.command.clone(), it.immediate));
                            st.input_mode = InputMode::Insert;
                            st.full_dirty = true;
                            if let Some((cmd, imm)) = picked {
                                if imm { handle_command(&mut st, &client, &tx, &cmd); } else { st.set_input(cmd); }
                            }
                        }
                        Key::Char(ch) => { st.palette_query.push(ch); st.palette_cursor = 0; st.full_dirty = true; }
                        _ => {}
                    },
                    InputMode::Command => match key {
                        Key::Esc => {
                            if st.comp_open {
                                close_comp(&mut st);
                                st.full_dirty = true;
                            } else {
                                st.ex_buf.clear();
                                st.ex_cursor = 0;
                                st.input_mode = InputMode::Normal;
                                st.full_dirty = true;
                            }
                        }
                        Key::Left | Key::CtrlB => {
                            st.ex_cursor = st.ex_cursor.saturating_sub(1);
                            st.input_dirty = true;
                        }
                        Key::Right | Key::CtrlF => {
                            st.ex_cursor = (st.ex_cursor + 1).min(st.ex_buf.chars().count());
                            st.input_dirty = true;
                        }
                        Key::Home | Key::CtrlA => { st.ex_cursor = 0; st.input_dirty = true; }
                        Key::End | Key::CtrlE => { st.ex_cursor = st.ex_buf.chars().count(); st.input_dirty = true; }
                        Key::Backspace => {
                            if st.ex_buf.is_empty() {
                                close_comp(&mut st);
                                st.input_mode = InputMode::Normal;
                                st.ex_cursor = 0;
                                st.full_dirty = true;
                            } else if st.ex_cursor > 0 {
                                let end_b = st.ex_buf.char_indices().nth(st.ex_cursor).map(|(i, _)| i).unwrap_or(st.ex_buf.len());
                                let start_b = st.ex_buf.char_indices().nth(st.ex_cursor - 1).map(|(i, _)| i).unwrap_or(0);
                                st.ex_buf.drain(start_b..end_b);
                                st.ex_cursor -= 1;
                                st.input_dirty = true;
                                refresh_comp_menu(&mut st);
                            }
                        }
                        Key::CtrlU => {
                            close_comp(&mut st);
                            st.ex_buf.clear();
                            st.ex_cursor = 0;
                            st.full_dirty = true;
                        }
                        Key::Tab => {
                            if !trigger_tab_completion(&mut st) {
                                st.toast("No command/arg completions.", false);
                            }
                        }
                        Key::BackTab => {
                            if st.comp_open && !st.completions.is_empty() {
                                cycle_tab_completion(&mut st, false);
                            }
                        }
                        Key::Up | Key::CtrlP if st.comp_open && !st.completions.is_empty() => cycle_tab_completion(&mut st, false),
                        Key::Down | Key::CtrlN if st.comp_open && !st.completions.is_empty() => cycle_tab_completion(&mut st, true),
                        Key::Enter => {
                            if st.comp_open && !st.completions.is_empty() {
                                if !st.comp_selected {
                                    let sel = st.completions[st.completion_idx].replacement.clone();
                                    apply_comp_token(&mut st, &sel);
                                }
                                close_comp(&mut st);
                                st.full_dirty = true;
                            } else {
                                let ex = std::mem::take(&mut st.ex_buf);
                                st.ex_cursor = 0;
                                st.input_mode = InputMode::Insert;
                                let tr = translate_ex_command(&ex);
                                if !tr.is_empty() {
                                    handle_command(&mut st, &client, &tx, &tr);
                                }
                                st.full_dirty = true;
                            }
                        }
                        Key::Char(ch) => {
                            let bi = st.ex_buf.char_indices().nth(st.ex_cursor).map(|(i, _)| i).unwrap_or(st.ex_buf.len());
                            st.ex_buf.insert(bi, ch);
                            st.ex_cursor += 1;
                            st.input_dirty = true;
                            refresh_comp_menu(&mut st);
                        }
                        _ => {}
                    },
                    InputMode::ReverseSearch => match key {
                        Key::Esc | Key::CtrlG => {
                            st.rev_search_buf.clear();
                            st.input_mode = InputMode::Insert;
                            st.full_dirty = true;
                        }
                        Key::Backspace => {
                            st.rev_search_buf.pop();
                            st.input_dirty = true;
                        }
                        Key::CtrlU => {
                            st.rev_search_buf.clear();
                            st.input_dirty = true;
                        }
                        Key::Enter | Key::Tab => {
                            if let Some(m) = st.reverse_history_match().map(str::to_string) {
                                st.set_input(m);
                            }
                            st.rev_search_buf.clear();
                            st.input_mode = InputMode::Insert;
                            st.full_dirty = true;
                        }
                        Key::Char(ch) => {
                            st.rev_search_buf.push(ch);
                            st.input_dirty = true;
                        }
                        _ => {}
                    },
                    InputMode::Find { backward } => match key {
                        Key::Esc => { st.find_buf.clear(); st.input_mode = InputMode::Normal; st.full_dirty = true; }
                        Key::Backspace => { if st.find_buf.pop().is_none() { st.input_mode = InputMode::Normal; } st.input_dirty = true; }
                        Key::Enter => {
                            let q = std::mem::take(&mut st.find_buf);
                            st.input_mode = InputMode::Normal;
                            st.jump_find(&q, backward);
                        }
                        Key::Char(ch) => { st.find_buf.push(ch); st.input_dirty = true; }
                        _ => {}
                    },
                    InputMode::Leader => match key {
                        Key::Esc => { st.input_mode = InputMode::Normal; st.full_dirty = true; }
                        _ => {
                            let tok = key_to_token(&key);
                            st.input_mode = InputMode::Insert;
                            st.full_dirty = true;
                            if !tok.is_empty()
                                && let Some(target) = st.keybinds.leader_lookup(&tok)
                            {
                                let _ = execute_keybind_target(&mut st, &client, &tx, &target, 1);
                            } else {
                                st.toast(format!("Unbound <Space>{tok}"), false);
                            }
                        }
                    },
                    InputMode::Normal | InputMode::Visual { .. } => {
                        let pane_w = if st.layout == LayoutMode::Focus {
                            last_size.0.saturating_sub(2).max(16)
                        } else {
                            ((last_size.0 * st.split_pct) / 100).saturating_sub(2).max(12)
                        };
                        let content_rows = last_size.1.saturating_sub(5).max(6);
                        let buf_lines: Vec<String> = build_main_lines(&st, pane_w)
                            .into_iter()
                            .map(|(_, s)| s)
                            .collect();
                        let buf_len = buf_lines.len().max(1);
                        let in_visual = matches!(st.input_mode, InputMode::Visual { .. });

                        // User KeybindRegistry overrides checked BEFORE hardcoded arms!
                        let tok = key_to_token(&key);
                        if !tok.is_empty() && st.pending_normal.is_none() {
                            let mode_key = if in_visual { "visual" } else { "normal" };
                            if let Some(target) = st.keybinds.lookup(mode_key, &tok) {
                                st.count_prefix = None;
                                let _ = execute_keybind_target(&mut st, &client, &tx, &target, buf_len);
                                continue;
                            }
                        }

                        // Pending two-key sequences (gg, dd, cc, yy, ya, C-w <h/j/k/l/w>, r<c>, f/F/t/T<c>)
                        if let Some(p) = st.pending_normal.take() {
                            if matches!(p, 'f' | 'F' | 't' | 'T')
                                && let Key::Char(target_c) = key
                            {
                                let cnt = st.count_prefix.take().unwrap_or(1);
                                st.last_char_find = Some((p, target_c));
                                for _ in 0..cnt {
                                    if st.buf_cursor_active {
                                        let ln = buf_lines.get(st.buf_cur_line).map(String::as_str).unwrap_or("");
                                        if let Some(nc) = find_char_in_line(ln, st.buf_cur_col, p, target_c) {
                                            st.buf_cur_col = nc;
                                        }
                                    } else {
                                        let (lb, le) = st.current_input_line_bounds();
                                        let line_s: String = st.input.chars().skip(lb).take(le - lb).collect();
                                        let col = st.cursor_char.saturating_sub(lb);
                                        if let Some(nc) = find_char_in_line(&line_s, col, p, target_c) {
                                            st.cursor_char = lb + nc;
                                        }
                                    }
                                }
                                st.full_dirty = true;
                                continue;
                            }
                            if p == 'r'
                                && let Key::Char(rep_c) = key
                            {
                                st.count_prefix = None;
                                if !st.buf_cursor_active && st.cursor_char < st.input.chars().count() {
                                    st.push_undo();
                                    let sb = st.byte_index_at_char(st.cursor_char);
                                    let eb = st.byte_index_at_char(st.cursor_char + 1);
                                    let mut buf = [0u8; 4];
                                    st.input.replace_range(sb..eb, rep_c.encode_utf8(&mut buf));
                                    st.input_dirty = true;
                                }
                                continue;
                            }
                            if p == '\x17' {
                                st.count_prefix = None;
                                match key {
                                    Key::Char('w') | Key::CtrlW => {
                                        st.pane_focus = if st.pane_focus == FocusPane::Left { FocusPane::Right } else { FocusPane::Left };
                                        if st.pane_focus == FocusPane::Right && st.layout == LayoutMode::Focus {
                                            st.layout = st.prev_layout;
                                        }
                                    }
                                    Key::Char('h') | Key::Left => st.pane_focus = FocusPane::Left,
                                    Key::Char('l') | Key::Right => {
                                        st.pane_focus = FocusPane::Right;
                                        if st.layout == LayoutMode::Focus { st.layout = st.prev_layout; }
                                    }
                                    _ => {}
                                }
                                st.full_dirty = true;
                                continue;
                            }
                            match (p, &key) {
                                ('g', Key::Char('g')) => {
                                    let line_no = st.count_prefix.take().map(|n| n.saturating_sub(1)).unwrap_or(0).min(buf_len - 1);
                                    if st.pane_focus == FocusPane::Right {
                                        let mx = right_tab_list_len(&st).saturating_sub(1);
                                        *active_tab_cursor_mut(&mut st) = line_no.min(mx);
                                    } else {
                                        st.buf_cursor_active = true;
                                        st.buf_cur_line = line_no;
                                        st.buf_cur_col = 0;
                                    }
                                    st.full_dirty = true;
                                    continue;
                                }
                                ('g', Key::Char('e')) => {
                                    let cnt = st.count_prefix.take().unwrap_or(1);
                                    if st.buf_cursor_active {
                                        for _ in 0..cnt {
                                            move_buf_word(&buf_lines, &mut st.buf_cur_line, &mut st.buf_cur_col, false, false, true);
                                        }
                                        st.full_dirty = true;
                                    } else {
                                        for _ in 0..cnt {
                                            st.move_input_word_left(false);
                                        }
                                    }
                                    continue;
                                }
                                ('d', Key::Char('d')) => {
                                    st.count_prefix = None;
                                    st.push_undo();
                                    st.kill_ring = st.input.clone();
                                    st.set_input(String::new());
                                    st.full_dirty = true;
                                    continue;
                                }
                                ('c', Key::Char('c')) => {
                                    st.count_prefix = None;
                                    st.push_undo();
                                    st.kill_ring = st.input.clone();
                                    st.set_input(String::new());
                                    st.input_mode = InputMode::Insert;
                                    st.full_dirty = true;
                                    continue;
                                }
                                ('y', Key::Char('y')) => {
                                    st.count_prefix = None;
                                    let (txt, _, _) = if st.buf_cursor_active {
                                        extract_visual_selection(&buf_lines, st.sel_anchor, st.buf_cur_line, st.buf_cur_col, st.input_mode)
                                    } else if let Some(last) = st.transcript.iter().rev().find(|e| e.role == "assistant" && !e.text.trim().is_empty()) {
                                        (last.text.clone(), 1, 1)
                                    } else {
                                        (String::new(), 1, 1)
                                    };
                                    if !txt.is_empty() {
                                        copy_to_clipboard(&txt, &mut stdout);
                                        st.kill_ring = txt;
                                        st.toast("Yanked to clipboard + /tmp/prom_yank.txt", false);
                                    }
                                    st.sel_anchor = None;
                                    st.input_mode = InputMode::Normal;
                                    st.full_dirty = true;
                                    continue;
                                }
                                ('y', Key::Char('a')) => {
                                    st.count_prefix = None;
                                    let (txt, s1, e1) = if st.buf_cursor_active {
                                        extract_visual_selection(&buf_lines, st.sel_anchor, st.buf_cur_line, st.buf_cur_col, st.input_mode)
                                    } else {
                                        let t = st.transcript.iter().rev().find(|e| e.role == "assistant" && !e.text.trim().is_empty()).map(|e| e.text.clone()).unwrap_or_default();
                                        (t, 1, 1)
                                    };
                                    if let Some((lbl, _)) = &st.viewer_file {
                                        let s_line = s1.saturating_sub(1).max(1);
                                        let e_line = e1.saturating_sub(1).max(s_line);
                                        st.insert_str_at_cursor(&format!("@{lbl}#L{s_line}-{e_line} "));
                                    } else if !txt.is_empty() {
                                        st.insert_str_at_cursor(&format!("Regarding `{}`: ", truncate_chars(&txt.replace('\n', " "), 140)));
                                    }
                                    st.sel_anchor = None;
                                    st.buf_cursor_active = false;
                                    st.viewer_file = None;
                                    st.input_mode = InputMode::Insert;
                                    st.full_dirty = true;
                                    continue;
                                }
                                _ => { st.count_prefix = None; }
                            }
                        }

                        // Numeric Vim count prefix (`5j`, `3w`, `12G`, etc.; `0` at empty count = BOL!)
                        if let Key::Char(d) = key
                            && d.is_ascii_digit()
                            && (st.count_prefix.is_some() || d != '0')
                        {
                            let digit = (d as u8 - b'0') as usize;
                            let next = st.count_prefix.unwrap_or(0).saturating_mul(10).saturating_add(digit).min(9999);
                            st.count_prefix = Some(next);
                            st.full_dirty = true;
                            continue;
                        }

                        let count = st.count_prefix.take().unwrap_or(1);

                        // Right-pane focus navigation across ALL 8 inspector tabs!
                        if st.pane_focus == FocusPane::Right && !in_visual {
                            match key {
                                Key::CtrlW => { st.pane_focus = FocusPane::Left; st.full_dirty = true; continue; }
                                Key::Esc => { st.pane_focus = FocusPane::Left; st.full_dirty = true; continue; }
                                Key::Char('j') | Key::Down => {
                                    let mx = right_tab_list_len(&st).saturating_sub(1);
                                    let c = active_tab_cursor_mut(&mut st);
                                    *c = (*c + count).min(mx);
                                    st.full_dirty = true;
                                    continue;
                                }
                                Key::Char('k') | Key::Up => {
                                    let c = active_tab_cursor_mut(&mut st);
                                    *c = c.saturating_sub(count);
                                    st.full_dirty = true;
                                    continue;
                                }
                                Key::Char('G') => {
                                    let mx = right_tab_list_len(&st).saturating_sub(1);
                                    *active_tab_cursor_mut(&mut st) = mx;
                                    st.full_dirty = true;
                                    continue;
                                }
                                Key::Char('g') => { st.pending_normal = Some('g'); st.full_dirty = true; continue; }
                                Key::Char('h') | Key::Left | Key::BackTab => { st.tab = st.tab.prev(); st.full_dirty = true; continue; }
                                Key::Char('l') | Key::Right | Key::Tab => { st.tab = st.tab.next(); st.full_dirty = true; continue; }
                                Key::Enter | Key::Char(' ') | Key::Char('d') | Key::Char('w') => {
                                    execute_right_tab_action(&mut st, &client, &tx, &key);
                                    continue;
                                }
                                _ => {}
                            }
                        }

                        match key {
                            Key::Esc => {
                                if st.kitty_inline_preview.take().is_some() {
                                    let _ = write!(stdout, "{}", delete_kitty_image(9001));
                                    let _ = stdout.flush();
                                    st.full_dirty = true;
                                } else if in_visual {
                                    st.sel_anchor = None;
                                    st.input_mode = InputMode::Normal;
                                    st.full_dirty = true;
                                } else if st.viewer_file.take().is_some() || st.buf_cursor_active {
                                    st.buf_cursor_active = false;
                                    st.sel_anchor = None;
                                    st.toast("Exited buffer cursor.", false);
                                    st.full_dirty = true;
                                } else if st.pane_focus == FocusPane::Right {
                                    st.pane_focus = FocusPane::Left;
                                    st.full_dirty = true;
                                } else if let Some(ctx) = &st.cancel_tx {
                                    let _ = ctx.send(true);
                                    st.toast("Cancelling...", false);
                                }
                            }
                            Key::Char('y') if in_visual => {
                                let (txt, _, _) = extract_visual_selection(&buf_lines, st.sel_anchor, st.buf_cur_line, st.buf_cur_col, st.input_mode);
                                copy_to_clipboard(&txt, &mut stdout);
                                st.kill_ring = txt;
                                st.sel_anchor = None;
                                st.input_mode = InputMode::Normal;
                                st.toast("Yanked Visual selection to clipboard!", false);
                                st.full_dirty = true;
                            }
                            Key::Enter | Key::Char('a') if in_visual => {
                                let (txt, s1, e1) = extract_visual_selection(&buf_lines, st.sel_anchor, st.buf_cur_line, st.buf_cur_col, st.input_mode);
                                if let Some((lbl, _)) = st.viewer_file.take() {
                                    let s_line = s1.saturating_sub(1).max(1);
                                    let e_line = e1.saturating_sub(1).max(s_line);
                                    st.insert_str_at_cursor(&format!("@{lbl}#L{s_line}-{e_line} "));
                                } else if !txt.is_empty() {
                                    st.insert_str_at_cursor(&format!("Regarding `{}`:\n", truncate_chars(&txt.replace('\n', " "), 220)));
                                }
                                st.sel_anchor = None;
                                st.buf_cursor_active = false;
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('v') | Key::Char('V') => {
                                let lw = key == Key::Char('V');
                                if in_visual && matches!(st.input_mode, InputMode::Visual { linewise } if linewise == lw) {
                                    st.sel_anchor = None;
                                    st.input_mode = InputMode::Normal;
                                } else {
                                    if !st.buf_cursor_active {
                                        st.buf_cursor_active = true;
                                        st.buf_cur_line = buf_len.saturating_sub(1);
                                        st.buf_cur_col = 0;
                                    }
                                    st.sel_anchor = Some((st.buf_cur_line, st.buf_cur_col));
                                    st.input_mode = InputMode::Visual { linewise: lw };
                                    st.toast("VISUAL (hjkl/wbeWBE/fFtT/%/HML move · y yank · Enter attach · Esc exit)", false);
                                }
                                st.full_dirty = true;
                            }
                            Key::CtrlW if !in_visual => {
                                st.pane_focus = if st.pane_focus == FocusPane::Left { FocusPane::Right } else { FocusPane::Left };
                                if st.pane_focus == FocusPane::Right && st.layout == LayoutMode::Focus {
                                    st.layout = st.prev_layout;
                                }
                                st.full_dirty = true;
                            }
                            Key::CtrlR if !in_visual => st.redo_input(),
                            Key::CtrlD => {
                                st.buf_cursor_active = true;
                                st.buf_cur_line = (st.buf_cur_line + 10 * count).min(buf_len - 1);
                                let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                st.buf_cur_col = st.buf_cur_col.min(lc.saturating_sub(1));
                                st.full_dirty = true;
                            }
                            Key::CtrlU | Key::CtrlB => {
                                if !st.buf_cursor_active { st.buf_cur_line = buf_len.saturating_sub(1); }
                                st.buf_cursor_active = true;
                                st.buf_cur_line = st.buf_cur_line.saturating_sub(10 * count);
                                let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                st.buf_cur_col = st.buf_cur_col.min(lc.saturating_sub(1));
                                st.full_dirty = true;
                            }
                            Key::Tab => { st.tab = st.tab.next(); st.full_dirty = true; }
                            Key::BackTab => { st.tab = st.tab.prev(); st.full_dirty = true; }
                            Key::Char(' ') | Key::Char(',') if !in_visual => { st.input_mode = InputMode::Leader; st.full_dirty = true; }
                            Key::Char(':') if !in_visual => { st.ex_buf.clear(); st.ex_cursor = 0; close_comp(&mut st); st.input_mode = InputMode::Command; st.full_dirty = true; }
                            Key::Char('/') if !in_visual => { st.find_buf.clear(); st.input_mode = InputMode::Find { backward: false }; st.full_dirty = true; }
                            Key::Char('?') if !in_visual => { st.find_buf.clear(); st.input_mode = InputMode::Find { backward: true }; st.full_dirty = true; }
                            Key::Char('n') if !st.find_query.is_empty() => { let (q, b) = (st.find_query.clone(), st.find_backward); st.jump_find(&q, b); }
                            Key::Char('N') if !st.find_query.is_empty() => { let (q, b) = (st.find_query.clone(), !st.find_backward); st.jump_find(&q, b); }
                            Key::Char('k') | Key::Up => {
                                if st.buf_cursor_active {
                                    st.buf_cur_line = st.buf_cur_line.saturating_sub(count);
                                    let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                    st.buf_cur_col = st.buf_cur_col.min(lc.saturating_sub(1));
                                    st.full_dirty = true;
                                } else if !st.move_input_vertical(-(count as isize)) {
                                    st.buf_cursor_active = true;
                                    st.buf_cur_line = buf_len.saturating_sub(1);
                                    let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                    st.buf_cur_col = st.buf_cur_col.min(lc.saturating_sub(1));
                                    st.full_dirty = true;
                                }
                            }
                            Key::Char('j') | Key::Down => {
                                if st.buf_cursor_active {
                                    st.buf_cur_line = (st.buf_cur_line + count).min(buf_len - 1);
                                    let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                    st.buf_cur_col = st.buf_cur_col.min(lc.saturating_sub(1));
                                    st.full_dirty = true;
                                } else if !st.move_input_vertical(count as isize) {
                                    st.main_scroll = st.main_scroll.saturating_sub(2 * count);
                                    st.full_dirty = true;
                                }
                            }
                            Key::Char('H') if st.buf_cursor_active => {
                                let (ws, _) = compute_left_window(&st, buf_lines.len(), content_rows);
                                st.buf_cur_line = ws.min(buf_len - 1);
                                st.buf_cur_col = 0;
                                st.full_dirty = true;
                            }
                            Key::Char('M') if st.buf_cursor_active => {
                                let (ws, we) = compute_left_window(&st, buf_lines.len(), content_rows);
                                st.buf_cur_line = ((ws + we) / 2).min(buf_len - 1);
                                st.buf_cur_col = 0;
                                st.full_dirty = true;
                            }
                            Key::Char('L') if st.buf_cursor_active => {
                                let (_, we) = compute_left_window(&st, buf_lines.len(), content_rows);
                                st.buf_cur_line = we.saturating_sub(1).min(buf_len - 1);
                                st.buf_cur_col = 0;
                                st.full_dirty = true;
                            }
                            Key::Char('G') => {
                                st.buf_cursor_active = true;
                                st.buf_cur_line = buf_len - 1;
                                st.buf_cur_col = 0;
                                st.main_scroll = 0;
                                st.full_dirty = true;
                            }
                            Key::Char('g') => { st.pending_normal = Some('g'); st.full_dirty = true; }
                            Key::Char('d') if !in_visual => { st.pending_normal = Some('d'); st.full_dirty = true; }
                            Key::Char('c') if !in_visual => { st.pending_normal = Some('c'); st.full_dirty = true; }
                            Key::Char('y') => { st.pending_normal = Some('y'); st.full_dirty = true; }
                            Key::Char('r') if !in_visual => { st.pending_normal = Some('r'); st.full_dirty = true; }
                            Key::Char('f') | Key::Char('F') | Key::Char('t') | Key::Char('T') => {
                                if let Key::Char(fc) = key {
                                    st.pending_normal = Some(fc);
                                    st.full_dirty = true;
                                }
                            }
                            Key::Char(';') => {
                                if let Some((fc, tc)) = st.last_char_find {
                                    for _ in 0..count {
                                        if st.buf_cursor_active {
                                            let ln = buf_lines.get(st.buf_cur_line).map(String::as_str).unwrap_or("");
                                            if let Some(nc) = find_char_in_line(ln, st.buf_cur_col, fc, tc) {
                                                st.buf_cur_col = nc;
                                            }
                                        }
                                    }
                                    st.full_dirty = true;
                                }
                            }
                            Key::Char('%') => {
                                if st.buf_cursor_active {
                                    let ln = buf_lines.get(st.buf_cur_line).map(String::as_str).unwrap_or("");
                                    if let Some(nc) = match_bracket_in_line(ln, st.buf_cur_col) {
                                        st.buf_cur_col = nc;
                                        st.full_dirty = true;
                                    }
                                } else {
                                    let (lb, le) = st.current_input_line_bounds();
                                    let line_s: String = st.input.chars().skip(lb).take(le - lb).collect();
                                    if let Some(nc) = match_bracket_in_line(&line_s, st.cursor_char.saturating_sub(lb)) {
                                        st.cursor_char = lb + nc;
                                        st.input_dirty = true;
                                    }
                                }
                            }
                            Key::Char('h') | Key::Left => {
                                if st.buf_cursor_active {
                                    for _ in 0..count {
                                        if st.buf_cur_col > 0 {
                                            st.buf_cur_col -= 1;
                                        } else if st.buf_cur_line > 0 {
                                            st.buf_cur_line -= 1;
                                            let plen = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                            st.buf_cur_col = plen.saturating_sub(1);
                                        }
                                    }
                                    st.full_dirty = true;
                                } else {
                                    st.cursor_char = st.cursor_char.saturating_sub(count);
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('l') | Key::Right => {
                                if st.buf_cursor_active {
                                    for _ in 0..count {
                                        let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                        if st.buf_cur_col + 1 < lc {
                                            st.buf_cur_col += 1;
                                        } else if st.buf_cur_line + 1 < buf_len {
                                            st.buf_cur_line += 1;
                                            st.buf_cur_col = 0;
                                        }
                                    }
                                    st.full_dirty = true;
                                } else {
                                    st.cursor_char = (st.cursor_char + count).min(st.input.chars().count());
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('w') | Key::Char('W') | Key::CtrlRight => {
                                let big = key == Key::Char('W');
                                if st.buf_cursor_active {
                                    for _ in 0..count {
                                        move_buf_word(&buf_lines, &mut st.buf_cur_line, &mut st.buf_cur_col, true, big, false);
                                    }
                                    st.full_dirty = true;
                                } else {
                                    for _ in 0..count { st.move_input_word_right(big); }
                                }
                            }
                            Key::Char('b') | Key::Char('B') | Key::CtrlLeft => {
                                let big = key == Key::Char('B');
                                if st.buf_cursor_active {
                                    for _ in 0..count {
                                        move_buf_word(&buf_lines, &mut st.buf_cur_line, &mut st.buf_cur_col, false, big, false);
                                    }
                                    st.full_dirty = true;
                                } else {
                                    for _ in 0..count { st.move_input_word_left(big); }
                                }
                            }
                            Key::Char('e') | Key::Char('E') => {
                                let big = key == Key::Char('E');
                                if st.buf_cursor_active {
                                    for _ in 0..count {
                                        move_buf_word(&buf_lines, &mut st.buf_cur_line, &mut st.buf_cur_col, true, big, true);
                                    }
                                    st.full_dirty = true;
                                } else {
                                    for _ in 0..count { st.move_input_word_end(big); }
                                }
                            }
                            Key::Char('0') | Key::Char('^') | Key::Home => {
                                if st.buf_cursor_active {
                                    let ln = buf_lines.get(st.buf_cur_line).map(String::as_str).unwrap_or("");
                                    st.buf_cur_col = if key == Key::Char('^') {
                                        ln.chars().take_while(|c| c.is_whitespace()).count()
                                    } else { 0 };
                                    st.full_dirty = true;
                                } else {
                                    st.cursor_char = st.current_input_line_bounds().0;
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('$') | Key::End => {
                                if st.buf_cursor_active {
                                    let lc = buf_lines.get(st.buf_cur_line).map(|s| s.chars().count()).unwrap_or(0);
                                    st.buf_cur_col = lc.saturating_sub(1);
                                    st.full_dirty = true;
                                } else {
                                    st.cursor_char = st.current_input_line_bounds().1;
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('x') if !in_visual && !st.buf_cursor_active => {
                                if st.cursor_char < st.input.chars().count() {
                                    st.push_undo();
                                    let sb = st.byte_index_at_char(st.cursor_char);
                                    let eb = st.byte_index_at_char((st.cursor_char + count).min(st.input.chars().count()));
                                    st.kill_ring = st.input[sb..eb].to_string();
                                    st.input.drain(sb..eb);
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('X') if !in_visual && !st.buf_cursor_active => {
                                if st.cursor_char > 0 {
                                    st.push_undo();
                                    let start_c = st.cursor_char.saturating_sub(count);
                                    let sb = st.byte_index_at_char(start_c);
                                    let eb = st.byte_index_at_char(st.cursor_char);
                                    st.kill_ring = st.input[sb..eb].to_string();
                                    st.input.drain(sb..eb);
                                    st.cursor_char = start_c;
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('D') if !in_visual && !st.buf_cursor_active => st.kill_to_end(),
                            Key::Char('C') if !in_visual && !st.buf_cursor_active => {
                                st.kill_to_end();
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('p') if !in_visual => {
                                st.buf_cursor_active = false;
                                st.yank_kill();
                                st.full_dirty = true;
                            }
                            Key::Char('s') if !in_visual && !st.buf_cursor_active => {
                                st.push_undo();
                                if st.cursor_char < st.input.chars().count() {
                                    st.delete_forward();
                                }
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('S') if !in_visual => {
                                st.push_undo();
                                st.kill_ring = st.input.clone();
                                st.set_input(String::new());
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('~') if !in_visual && !st.buf_cursor_active => {
                                if let Some(ch) = st.input.chars().nth(st.cursor_char) {
                                    st.push_undo();
                                    let flipped = if ch.is_lowercase() {
                                        ch.to_uppercase().collect::<String>()
                                    } else {
                                        ch.to_lowercase().collect::<String>()
                                    };
                                    let sb = st.byte_index_at_char(st.cursor_char);
                                    let eb = st.byte_index_at_char(st.cursor_char + 1);
                                    st.input.replace_range(sb..eb, &flipped);
                                    st.cursor_char = (st.cursor_char + 1).min(st.input.chars().count());
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('J') if !in_visual && !st.buf_cursor_active => {
                                let (_, le) = st.current_input_line_bounds();
                                if le < st.input.chars().count() {
                                    st.push_undo();
                                    let sb = st.byte_index_at_char(le);
                                    let eb = st.byte_index_at_char(le + 1);
                                    st.input.replace_range(sb..eb, " ");
                                    st.input_dirty = true;
                                }
                            }
                            Key::Char('i') => {
                                st.buf_cursor_active = false;
                                st.viewer_file = None;
                                st.sel_anchor = None;
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('I') => {
                                st.buf_cursor_active = false;
                                st.viewer_file = None;
                                st.sel_anchor = None;
                                st.cursor_char = st.current_input_line_bounds().0;
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('a') => {
                                st.buf_cursor_active = false;
                                st.viewer_file = None;
                                st.sel_anchor = None;
                                st.cursor_char = (st.cursor_char + 1).min(st.input.chars().count());
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('A') => {
                                st.buf_cursor_active = false;
                                st.viewer_file = None;
                                st.sel_anchor = None;
                                st.cursor_char = st.current_input_line_bounds().1;
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('o') => {
                                st.buf_cursor_active = false;
                                st.viewer_file = None;
                                st.sel_anchor = None;
                                st.insert_char('\n');
                                st.input_mode = InputMode::Insert;
                                st.full_dirty = true;
                            }
                            Key::Char('u') => st.undo_input(),
                            Key::Char('q') => {
                                if st.viewer_file.take().is_some() || st.buf_cursor_active {
                                    st.buf_cursor_active = false;
                                    st.sel_anchor = None;
                                    st.input_mode = InputMode::Normal;
                                    st.full_dirty = true;
                                } else {
                                    if st.msgs.len() > 2 && !st.incognito {
                                        let _ = st.save_current_session(None);
                                    }
                                    st.persist_ui_settings();
                                    if !st.incognito {
                                        save_persistent_history(&st.history);
                                        let _ = st.undo.save_to_file(&default_undo_journal_path());
                                    }
                                    if let Some(mut srv) = st.managed_server.take() {
                                        srv.stop();
                                    }
                                    st.quit = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    InputMode::Insert => {
                        let ins_tok = key_to_token(&key);
                        if !ins_tok.is_empty()
                            && !matches!(key, Key::Char(_))
                            && let Some(target) = st.keybinds.lookup("insert", &ins_tok)
                        {
                            let _ = execute_keybind_target(&mut st, &client, &tx, &target, 1);
                            continue;
                        }
                        match key {
                            Key::Esc => {
                                if st.comp_open {
                                    close_comp(&mut st);
                                    st.full_dirty = true;
                                } else if let Some(ctx) = &st.cancel_tx {
                                    let _ = ctx.send(true);
                                    st.toast("Cancelling stream...", false);
                                } else if st.vim_enabled {
                                    st.input_mode = InputMode::Normal;
                                    st.pending_normal = None;
                                    st.full_dirty = true;
                                }
                            }
                            Key::CtrlD => st.quit = true,
                            Key::Tab => {
                                if !trigger_tab_completion(&mut st) {
                                    close_comp(&mut st);
                                    st.tab = st.tab.next();
                                    st.full_dirty = true;
                                }
                            }
                            Key::BackTab => {
                                if st.comp_open && !st.completions.is_empty() {
                                    cycle_tab_completion(&mut st, false);
                                } else {
                                    st.tab = st.tab.prev();
                                    st.full_dirty = true;
                                }
                            }
                            Key::CtrlR => {
                                close_comp(&mut st);
                                st.rev_search_buf.clear();
                                st.input_mode = InputMode::ReverseSearch;
                                st.full_dirty = true;
                            }
                            Key::Paste(pasted) => {
                                close_comp(&mut st);
                                let clean: String = pasted
                                    .replace("\r\n", "\n")
                                    .replace('\r', "\n")
                                    .chars()
                                    .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
                                    .collect();
                                if !clean.is_empty() {
                                    st.push_undo();
                                    st.insert_str_at_cursor(&clean);
                                }
                                st.full_dirty = true;
                            }
                            Key::Up | Key::CtrlP => {
                                if st.comp_open && !st.completions.is_empty() {
                                    cycle_tab_completion(&mut st, false);
                                } else if st.move_input_vertical(-1) {
                                    // moved cursor up inside multiline prompt
                                } else if st.tab == RightTab::Models && st.input.is_empty() {
                                    st.model_cursor = st.model_cursor.saturating_sub(1);
                                    st.full_dirty = true;
                                } else if !st.history.is_empty() {
                                    if st.history_idx.is_none() {
                                        st.saved_draft = st.input.clone();
                                    }
                                    let next_idx = match st.history_idx {
                                        None => st.history.len() - 1,
                                        Some(i) => i.saturating_sub(1),
                                    };
                                    st.history_idx = Some(next_idx);
                                    let h = st.history[next_idx].clone();
                                    st.set_input(h);
                                }
                            }
                            Key::Down | Key::CtrlN => {
                                if st.comp_open && !st.completions.is_empty() {
                                    cycle_tab_completion(&mut st, true);
                                } else if st.move_input_vertical(1) {
                                    // moved cursor down inside multiline prompt
                                } else if st.tab == RightTab::Models && st.input.is_empty() {
                                    let mx = st.filtered_models().len().saturating_sub(1);
                                    st.model_cursor = (st.model_cursor + 1).min(mx);
                                    st.full_dirty = true;
                                } else if let Some(i) = st.history_idx {
                                    if i + 1 < st.history.len() {
                                        st.history_idx = Some(i + 1);
                                        let h = st.history[i + 1].clone();
                                        st.set_input(h);
                                    } else {
                                        st.history_idx = None;
                                        let draft = std::mem::take(&mut st.saved_draft);
                                        st.set_input(draft);
                                    }
                                }
                            }
                            Key::Left | Key::CtrlB => { if st.cursor_char > 0 { st.cursor_char -= 1; st.input_dirty = true; } refresh_comp_menu(&mut st); }
                            Key::Right | Key::CtrlF => { if st.cursor_char < st.input.chars().count() { st.cursor_char += 1; st.input_dirty = true; } refresh_comp_menu(&mut st); }
                            Key::Home | Key::CtrlA => { st.cursor_char = st.current_input_line_bounds().0; st.input_dirty = true; }
                            Key::End | Key::CtrlE => { st.cursor_char = st.current_input_line_bounds().1; st.input_dirty = true; }
                            Key::Alt('b') | Key::CtrlLeft => st.word_left(),
                            Key::Alt('f') | Key::CtrlRight => st.word_right(),
                            Key::Alt('d') => st.delete_word_forward(),
                            Key::AltEnter => { close_comp(&mut st); st.insert_char('\n'); }
                            Key::Backspace => {
                                st.delete_back();
                                refresh_comp_menu(&mut st);
                            }
                            Key::Delete => {
                                st.delete_forward();
                                refresh_comp_menu(&mut st);
                            }
                            Key::CtrlW | Key::AltBackspace => { close_comp(&mut st); st.push_undo(); st.delete_word_back(); }
                            Key::CtrlK => { close_comp(&mut st); st.kill_to_end(); }
                            Key::CtrlY => { close_comp(&mut st); st.yank_kill(); }
                            Key::CtrlU => { close_comp(&mut st); st.push_undo(); st.set_input(String::new()); st.full_dirty = true; }
                            Key::CtrlZ | Key::CtrlUnderscore => { close_comp(&mut st); st.undo_input(); }
                            Key::Enter => {
                                if st.comp_open && !st.completions.is_empty() {
                                    if !st.comp_selected {
                                        let sel = st.completions[st.completion_idx].replacement.clone();
                                        apply_comp_token(&mut st, &sel);
                                    }
                                    close_comp(&mut st);
                                    st.full_dirty = true;
                                } else if st.input.is_empty() && st.tab == RightTab::Models {
                                    let chosen = st.filtered_models().get(st.model_cursor).map(|(_, m)| m.id.clone());
                                    if let Some(mid) = chosen {
                                        st.main_ep = LlmEndpoint::remote_model(mid, st.api_key.clone());
                                        st.toast(format!("Main -> {} ({})", short_model(&st.main_ep.model), st.price_for(&st.main_ep)), true);
                                    }
                                } else {
                                    let line = std::mem::take(&mut st.input);
                                    st.cursor_char = 0;
                                    st.input_dirty = true;
                                    handle_command(&mut st, &client, &tx, &line);
                                }
                            }
                            Key::Char(ch) => {
                                st.insert_char(ch);
                                refresh_comp_menu(&mut st);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        if st.main_streaming && last_spin.elapsed() >= Duration::from_millis(120) {
            last_spin = Instant::now();
            st.spinner_tick = st.spinner_tick.wrapping_add(1);
            st.full_dirty = true;
        }

        let want_full = st.full_dirty
            && (!st.main_streaming || last_full_paint.elapsed() >= full_frame_interval || !st.input_dirty);
        if want_full {
            st.full_dirty = false;
            st.input_dirty = false;
            last_full_paint = Instant::now();
            let frame = render_frame(&st, last_size.0, last_size.1);
            let _ = stdout.write_all(frame.as_bytes());
            let _ = stdout.flush();
        } else if st.input_dirty {
            st.input_dirty = false;
            let row = format_input_row(&st, last_size.0, last_size.1);
            let _ = stdout.write_all(row.as_bytes());
            let _ = stdout.flush();
        }

        tokio::task::yield_now().await;
    }

    let _ = write!(stdout, "{}\x1b[?1049l\x1b[?25h\x1b[0m", delete_kitty_image(9001));
    let _ = stdout.flush();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vim_cross_line_word_motions_and_brackets() {
        let lines = vec![
            "alpha beta".to_string(),
            "   ".to_string(),
            "gamma(delta) epsilon".to_string(),
        ];
        // Forward word `w` crosses blank line into `gamma`
        let (mut l, mut c) = (0usize, 6usize); // on 'beta'
        move_buf_word(&lines, &mut l, &mut c, true, false, false);
        assert_eq!((l, c), (2, 0));

        // Backward word `b` crosses blank line back to `beta`
        move_buf_word(&lines, &mut l, &mut c, false, false, false);
        assert_eq!((l, c), (0, 6));

        // Bracket match `%` finds closing `)` on line 2
        assert_eq!(match_bracket_in_line(&lines[2], 5), Some(11));
        assert_eq!(find_char_in_line(&lines[2], 0, 'f', '('), Some(5));
        assert_eq!(find_char_in_line(&lines[2], 0, 't', '('), Some(4));
    }

    #[test]
    fn interactive_state_completes_multiarg_and_swaps_focus() {
        let mut st = AppState::new(LiveTuiConfig {
            lane: Lane::Coding,
            tier: Tier::Caveman,
            mode: OnlineMode::Offline,
            local_base_url: "http://127.0.0.1:8080/v1".into(),
            main_endpoint: LlmEndpoint::remote_model("TEE/qwen4-35b-a3b-uncensored", None),
            worker_endpoint: LlmEndpoint::remote_model("TEE/qwen4-35b-a3b-uncensored", None),
            api_key: None,
            max_steps: 2,
            cua_policy: CuaSafetyPolicy::DryRun,
            osd_enabled: false,
            initial_layout: LayoutMode::Split,
            resume_id: None,
        });
        st.input = "/3d w".into();
        st.cursor_char = 5;
        assert!(trigger_tab_completion(&mut st));
        assert_eq!(st.input, "/3d world"); // LCP of `world` & `world-studio`
        assert!(st.comp_open);
        let sel = st.completions[st.completion_idx].replacement.clone();
        apply_comp_token(&mut st, &sel);
        close_comp(&mut st);
        assert_eq!(st.input, "/3d world ");
        st.insert_char('i');
        assert!(trigger_tab_completion(&mut st));
        assert_eq!(st.input, "/3d world island ");

        // Colon Ex-mode token splicing preserves multi-arg state
        st.input_mode = InputMode::Command;
        st.ex_buf = "online l".into();
        st.ex_cursor = st.ex_buf.len();
        assert!(trigger_tab_completion(&mut st));
        assert_eq!(st.ex_buf, "online lane ");

        // Keybind lookup + frame rendering
        assert_eq!(st.pane_focus as u8, FocusPane::Left as u8);
        st.pane_focus = FocusPane::Right;
        let frame = render_frame(&st, 120, 32);
        assert!(frame.contains("[FOCUS]"));

        // Wave 13: OSC 52 clipboard formatting (plain + tmux DCS passthrough)
        assert_eq!(format_osc52_sequence("hi", false), "\x1b]52;c;aGk=\x07");
        assert_eq!(format_osc52_sequence("hi", true), "\x1bPtmux;\x1b\x1b]52;c;aGk=\x07\x1b\\");

        // Wave 14: Ultra-narrow viewport (38x12) across Split/Wide/Quad/Palette renders without panic
        for lm in [LayoutMode::Split, LayoutMode::Wide, LayoutMode::Quad] {
            st.layout = lm;
            assert!(!render_frame(&st, 38, 12).is_empty());
        }
        st.input_mode = InputMode::Palette;
        assert!(!render_frame(&st, 38, 12).is_empty());
    }
}
