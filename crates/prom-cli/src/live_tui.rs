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
    CuaAction, CuaSafetyPolicy, OsdStatus, detect_capabilities, execute_cua_action, now_unix_ms,
    push_osd_toast, query_hyprland_windows, spawn_detached_terminal, write_osd_status,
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
    format_help_text, record_and_transcribe_voice, render_inline_png_summary, run_3d_cmd,
    run_codemap_cmd, run_commit_cmd, run_forget_cmd, run_heartbeat_cmd, run_inventory_cmd,
    run_mcp_cmd, run_note_cmd, run_power_cmd, run_prior_art_async, run_prior_art_cmd,
    run_recall_cmd, run_remember_cmd, run_speak_cmd, run_stone_cmd, run_teach_kg_cmd,
    run_tutor_cmd, run_vault_cmd, run_vpn_cmd, run_worktree_cmd, run_harness_benchmark,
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

#[derive(Clone, Copy, PartialEq, Eq)]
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

    fn push_osd(&self, activity: &str) {
        write_osd_status(&OsdStatus {
            ts_ms: now_unix_ms(),
            mode: self.mode.as_str().to_string(),
            model: self.main_ep.model.clone(),
            cua_policy: format!("{:?}", self.cua_policy),
            activity: activity.chars().take(120).collect(),
            tok_per_s: self.main_tok_s,
            active_workers: self.active_workers(),
        });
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

fn history_file_path() -> PathBuf {
    prometheus_config_dir()
        .map(|d| d.join("history.txt"))
        .unwrap_or_else(|| PathBuf::from("prom_history.txt"))
}

fn load_persistent_history() -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(history_file_path()) else {
        return Vec::new();
    };
    let mut out: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if out.len() > 200 {
        out.drain(..out.len() - 200);
    }
    out
}

fn save_persistent_history(hist: &[String]) {
    let p = history_file_path();
    if let Some(par) = p.parent() {
        let _ = std::fs::create_dir_all(par);
    }
    let start = hist.len().saturating_sub(200);
    let _ = std::fs::write(p, format!("{}\n", hist[start..].join("\n")));
}

fn build_main_lines(st: &AppState, inner_w: usize) -> Vec<(&'static str, String)> {
    let mut lines = Vec::new();
    if let Some((lbl, vlines)) = &st.viewer_file {
        lines.push(("\x1b[1;36m", format!("📄 {lbl}  ({} lines · h/j/k/w/b move · v/V sel · y yank · Enter attach · q close)", vlines.len())));
        for ln in vlines {
            lines.push(("\x1b[38;5;252m", truncate_chars(ln, inner_w)));
        }
        return lines;
    }
    for entry in &st.transcript {
        match entry.role {
            "user" => {
                for (i, ln) in wrap_text(&entry.text, inner_w.saturating_sub(2))
                    .into_iter()
                    .enumerate()
                {
                    let p = if i == 0 { "› " } else { "  " };
                    lines.push(("\x1b[1;33m", format!("{p}{ln}")));
                }
            }
            "assistant" => {
                if st.show_thoughts && !entry.thinking.is_empty() {
                    let preview = if entry.text.is_empty() {
                        entry.thinking.chars().rev().take(inner_w.saturating_sub(4)).collect::<String>().chars().rev().collect()
                    } else {
                        truncate_chars(&entry.thinking.replace('\n', " "), inner_w.saturating_sub(4))
                    };
                    lines.push(("\x1b[38;5;244m", format!("💭 {preview}")));
                }
                if !entry.text.is_empty() {
                    for ln in wrap_text(&entry.text, inner_w) {
                        lines.push(("\x1b[38;5;254m", ln));
                    }
                }
            }
            "tool" => {
                let txt = if st.verbose_tools {
                    entry.text.clone()
                } else {
                    entry.text.split_whitespace().next().unwrap_or("tool").to_string()
                };
                for ln in wrap_text(&txt, inner_w.saturating_sub(2)) {
                    lines.push(("\x1b[38;5;75m", format!("⚙ {ln}")));
                }
            }
            "err" => {
                for ln in wrap_text(&entry.text, inner_w) {
                    lines.push(("\x1b[1;31m", ln));
                }
            }
            _ => {
                for ln in wrap_text(&entry.text, inner_w) {
                    lines.push(("\x1b[38;5;245m", ln));
                }
            }
        }
        lines.push(("", String::new()));
    }
    lines
}

fn render_left_cell_line(
    base_col: &str,
    text: &str,
    width: usize,
    is_cur_line: bool,
    cur_col: usize,
    sel_cols: Option<(usize, usize)>,
) -> String {
    if !is_cur_line && sel_cols.is_none() && text.contains('\x1b') {
        return format!("{text}\x1b[0m");
    }
    let mut chars: Vec<char> = text.chars().take(width).collect();
    let orig_len = chars.len();
    if chars.len() < width {
        chars.resize(width, ' ');
    }
    if !is_cur_line && sel_cols.is_none() {
        let s: String = chars.into_iter().collect();
        return format!("{base_col}{s}\x1b[0m");
    }
    let mut out = String::with_capacity(width + 32);
    let line_bg = if is_cur_line { "\x1b[48;5;236m" } else { "" };
    for (idx, ch) in chars.iter().enumerate() {
        let in_sel = sel_cols.map(|(a, b)| idx >= a && idx <= b).unwrap_or(false);
        let at_cur = is_cur_line && idx == cur_col.min(orig_len.min(width.saturating_sub(1)));
        if at_cur {
            out.push_str(&format!("\x1b[7;1;36m{ch}\x1b[0m"));
        } else if in_sel {
            out.push_str(&format!("\x1b[48;5;24m\x1b[1;37m{ch}\x1b[0m"));
        } else {
            out.push_str(&format!("{base_col}{line_bg}{ch}\x1b[0m"));
        }
    }
    out
}

fn compute_left_window(st: &AppState, total: usize, vp_h: usize) -> (usize, usize) {
    if total <= vp_h {
        return (0, total);
    }
    if st.buf_cursor_active {
        let cur = st.buf_cur_line.min(total - 1);
        let half = vp_h / 2;
        let start = cur.saturating_sub(half).min(total - vp_h);
        return (start, (start + vp_h).min(total));
    }
    let scroll = st.main_scroll.min(total.saturating_sub(vp_h));
    let end = total.saturating_sub(scroll);
    let start = end.saturating_sub(vp_h);
    (start, end)
}

fn selection_cols_for_line(st: &AppState, abs_line: usize, line_len: usize) -> Option<(usize, usize)> {
    let (al, ac) = st.sel_anchor?;
    let (bl, bc) = (st.buf_cur_line, st.buf_cur_col);
    let ((s_l, s_c), (e_l, e_c)) = if (al, ac) <= (bl, bc) { ((al, ac), (bl, bc)) } else { ((bl, bc), (al, ac)) };
    if abs_line < s_l || abs_line > e_l {
        return None;
    }
    let linewise = matches!(st.input_mode, InputMode::Visual { linewise: true });
    if linewise {
        return Some((0, line_len));
    }
    let c0 = if abs_line == s_l { s_c } else { 0 };
    let c1 = if abs_line == e_l { e_c } else { line_len };
    Some((c0.min(c1), c0.max(c1)))
}

fn build_workers_lines(st: &AppState, inner_w: usize) -> Vec<(&'static str, String)> {
    let focused = st.pane_focus == FocusPane::Right && st.tab == RightTab::Workers;
    let mut out = vec![
        (
            "\x1b[38;5;245m",
            format!("Worker: {} ({}) · Enter inspect", short_model(&st.worker_ep.model), st.price_for(&st.worker_ep)),
        ),
        ("\x1b[38;5;240m", "─".repeat(inner_w)),
    ];
    if st.workers.is_empty() {
        out.push(("\x1b[38;5;244m", "No workers yet.".into()));
        out.push(("\x1b[38;5;117m", "  /ask <prompt>".into()));
        out.push(("\x1b[38;5;117m", "  /ask #2 | <prompt>".into()));
        out.push(("\x1b[38;5;117m", "  /fanout <prompt>".into()));
    } else {
        let cur = st.workers_cursor.min(st.workers.len().saturating_sub(1));
        let rev_list: Vec<(usize, &WorkerSlot)> = st.workers.iter().enumerate().rev().take(6).collect();
        for (idx, w) in rev_list {
            let is_sel = focused && idx == cur;
            let col = if is_sel {
                "\x1b[48;5;24m\x1b[1;37m"
            } else {
                match w.status.as_str() {
                    "RUN" => "\x1b[1;36m",
                    "DONE" => "\x1b[1;32m",
                    _ => "\x1b[1;31m",
                }
            };
            let prefix = if is_sel { "▸" } else { " " };
            out.push((
                col,
                pad_to(
                    &format!("{prefix}#{} [{}] [{}] {} ({}) {:.0}t/s", w.id, w.status, w.badge, short_model(&w.model), w.price, w.tok_per_s),
                    inner_w,
                ),
            ));
            if !w.prompt_preview.is_empty() {
                out.push(("\x1b[38;5;244m", truncate_chars(&format!("› {}", w.prompt_preview), inner_w)));
            }
            let body = if w.output.is_empty() && w.status == "RUN" {
                "streaming...".to_string()
            } else {
                w.output.clone()
            };
            let w_lines = wrap_text(&body, inner_w);
            let skip = w_lines.len().saturating_sub(4);
            for ln in &w_lines[skip..] {
                out.push(("\x1b[38;5;252m", ln.clone()));
            }
            out.push(("\x1b[38;5;238m", "·".repeat(inner_w.min(20))));
        }
    }
    out
}

fn build_inspector_lines(st: &AppState, inner_w: usize, max_rows: usize) -> Vec<(&'static str, String)> {
    let mut lines = Vec::new();
    let rfocus = st.pane_focus == FocusPane::Right;
    match st.tab {
        RightTab::Workers => return build_workers_lines(st, inner_w),
        RightTab::Models => {
            let hdr = if st.model_filter.is_empty() {
                "Price-ranked NanoGPT (Enter=Main · w=Worker)"
            } else {
                "Filtered (/models clear · Enter=Main)"
            };
            lines.push(("\x1b[38;5;245m", truncate_chars(hdr, inner_w)));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            let filtered = st.filtered_models();
            let win = max_rows.saturating_sub(3).max(4);
            let cur = st.model_cursor.min(filtered.len().saturating_sub(1));
            let off = cur.saturating_sub(win / 2);
            for (vi, (ri, m)) in filtered.iter().enumerate().skip(off).take(win) {
                let mark = match (m.id == st.main_ep.model, m.id == st.worker_ep.model) {
                    (true, true) => "MW",
                    (true, false) => "M ",
                    (false, true) => "W ",
                    _ => "  ",
                };
                let col = if vi == cur {
                    "\x1b[48;5;24m\x1b[1;37m"
                } else if m.id == st.main_ep.model {
                    "\x1b[1;36m"
                } else if m.is_uncensored {
                    "\x1b[38;5;215m"
                } else {
                    "\x1b[38;5;252m"
                };
                let ln = format!("{mark}#{:<2} {:>11} {:>3} {} [{}]", ri + 1, m.price_label(), format_ctx(m.context_length), short_model(&m.id), m.badges());
                lines.push((col, pad_to(&ln, inner_w)));
            }
        }
        RightTab::Plan => {
            let done = st.plan.iter().filter(|p| p.status == PlanStatus::Done).count();
            lines.push(("\x1b[38;5;245m", format!("Plan ({done}/{}) · Enter exec · Space toggle · d del", st.plan.len())));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            if st.plan.is_empty() {
                lines.push(("\x1b[38;5;244m", "No steps yet. Run /plan <step> or /do <goal>.".into()));
            } else {
                let win = max_rows.saturating_sub(3).max(4);
                let cur = st.plan_cursor.min(st.plan.len().saturating_sub(1));
                let off = cur.saturating_sub(win / 2);
                for (i, step) in st.plan.iter().enumerate().skip(off).take(win) {
                    let col = if rfocus && i == cur {
                        "\x1b[48;5;24m\x1b[1;37m"
                    } else {
                        match step.status {
                            PlanStatus::Done => "\x1b[1;32m",
                            PlanStatus::Running => "\x1b[1;36m",
                            PlanStatus::Failed => "\x1b[1;31m",
                            PlanStatus::Pending => "\x1b[38;5;252m",
                        }
                    };
                    lines.push((col, pad_to(&format!("{} #{}: {}", step.status.symbol(), step.id, step.title), inner_w)));
                }
            }
        }
        RightTab::Files => {
            lines.push(("\x1b[38;5;245m", truncate_chars(&format!("cwd: {} · Enter /cat · d unpin", st.cwd.display()), inner_w)));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            lines.push(("\x1b[1;36m", format!("Pinned ({}) · /pin <path>", st.pins.len())));
            if st.pins.is_empty() {
                lines.push(("\x1b[38;5;244m", "  (none — use @file#L1-L40 or /pin)".into()));
            } else {
                let cur = st.files_cursor.min(st.pins.len().saturating_sub(1));
                for (i, p) in st.pins.iter().enumerate() {
                    let col = if rfocus && i == cur { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[38;5;114m" };
                    lines.push((col, pad_to(&format!("  📌 {p}"), inner_w)));
                }
            }
            lines.push(("", String::new()));
            lines.push(("\x1b[1;36m", "Session $VARS (/var):".into()));
            for (k, v) in &st.persisted_vars {
                lines.push(("\x1b[38;5;215m", truncate_chars(&format!("  ${k}={v}"), inner_w)));
            }
        }
        RightTab::Macros => {
            lines.push(("\x1b[38;5;245m", "Macros (Enter run · /macro <name> · F5-F7)".into()));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            let win = (max_rows.saturating_sub(3) / 2).max(2);
            let cur = st.macros_cursor.min(st.macros.len().saturating_sub(1));
            let off = cur.saturating_sub(win / 2);
            for (i, m) in st.macros.iter().enumerate().skip(off).take(win) {
                let col = if rfocus && i == cur { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[1;33m" };
                lines.push((col, pad_to(&format!("[{}] {} ({})", m.hotkey.as_deref().unwrap_or("-"), m.name, m.steps.len()), inner_w)));
                lines.push(("\x1b[38;5;246m", truncate_chars(&format!("  {}", m.description), inner_w)));
            }
        }
        RightTab::Sessions => {
            lines.push(("\x1b[38;5;245m", "Sessions (Enter resume · /save · /resume)".into()));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            lines.push(("\x1b[1;32m", truncate_chars(&format!("Active: {} ({})", st.session_title, st.session_id), inner_w)));
            let win = max_rows.saturating_sub(4).max(4);
            let cur = st.sessions_cursor.min(st.sessions.len().saturating_sub(1));
            let off = cur.saturating_sub(win / 2);
            for (i, s) in st.sessions.iter().enumerate().skip(off).take(win) {
                let tag = if s.legacy { "PY" } else { "RS" };
                let col = if rfocus && i == cur {
                    "\x1b[48;5;24m\x1b[1;37m"
                } else if s.legacy {
                    "\x1b[38;5;244m"
                } else {
                    "\x1b[38;5;252m"
                };
                lines.push((col, pad_to(&format!("[{tag}] {:>3}m  {} ({})", s.msg_count, s.title, s.id), inner_w)));
            }
        }
        RightTab::Cua => {
            lines.push(("\x1b[38;5;245m", format!("CUA:{:?} | OSD:{} · Enter inspect", st.cua_policy, if st.osd_enabled { "ON" } else { "OFF" })));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            lines.push(("\x1b[1;36m", "Windows (/windows):".into()));
            let w_cur = st.cua_cursor.min(st.windows_snapshot.len().saturating_sub(1));
            for (i, w) in st.windows_snapshot.iter().enumerate().take(5) {
                let col = if rfocus && i == w_cur { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[38;5;252m" };
                lines.push((col, pad_to(&format!("  {w}"), inner_w)));
            }
            lines.push(("", String::new()));
            lines.push(("\x1b[1;36m", "Actions:".into()));
            for a in st.cua_log.iter().rev().take(8) {
                lines.push(("\x1b[38;5;114m", truncate_chars(&format!("  {a}"), inner_w)));
            }
        }
        RightTab::Events => {
            lines.push(("\x1b[38;5;245m", format!("Events ({}) · Enter show · /doctor", st.events.len())));
            lines.push(("\x1b[38;5;240m", "─".repeat(inner_w)));
            let win = max_rows.saturating_sub(3).max(4);
            let rev: Vec<(usize, &String)> = st.events.iter().enumerate().rev().collect();
            let cur = st.events_cursor.min(rev.len().saturating_sub(1));
            let off = cur.saturating_sub(win / 2);
            for (vi, (_, ev)) in rev.iter().enumerate().skip(off).take(win) {
                let col = if rfocus && vi == cur { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[38;5;110m" };
                lines.push((col, pad_to(&format!("• {ev}"), inner_w)));
            }
        }
    }
    lines
}

fn format_input_row(st: &AppState, cols: usize, rows: usize) -> String {
    if let Some(req) = &st.pending_approval {
        let prompt_lbl = "[ALLOW? y/n] ";
        let shown = truncate_chars(&req.command, cols.saturating_sub(prompt_lbl.len() + 2));
        let cur = prompt_lbl.len() + shown.chars().count() + 1;
        return format!("\x1b[{rows};1H\x1b[1;33m{prompt_lbl}\x1b[0m{shown}\x1b[K\x1b[{rows};{cur}H\x1b[?25h");
    }

    let (prompt_lbl, shown_line, cur_char, color) = match st.input_mode {
        InputMode::Command => (
            ":".to_string(),
            st.ex_buf.clone(),
            st.ex_cursor.min(st.ex_buf.chars().count()),
            "\x1b[1;35m",
        ),
        InputMode::Find { backward } => (
            if backward { "?" } else { "/" }.to_string(),
            st.find_buf.clone(),
            st.find_buf.chars().count(),
            "\x1b[1;33m",
        ),
        InputMode::ReverseSearch => {
            let m = st.reverse_history_match().unwrap_or("");
            let disp = format!("{}' => {}", st.rev_search_buf, truncate_chars(m, 48));
            let cpos = st.rev_search_buf.chars().count() + 1;
            return format!(
                "\x1b[{rows};1H\x1b[1;33m(rev-i)'\x1b[0m{disp}\x1b[K\x1b[{rows};{}H\x1b[?25h",
                9 + cpos
            );
        }
        InputMode::Palette => (
            "palette> ".to_string(),
            st.palette_query.clone(),
            st.palette_query.chars().count(),
            "\x1b[1;36m",
        ),
        InputMode::Leader => (
            "SPC- ".to_string(),
            st.input.clone(),
            st.cursor_char,
            "\x1b[1;33m",
        ),
        _ => {
            let lines: Vec<&str> = st.input.split('\n').collect();
            let total_l = lines.len();
            if total_l <= 1 {
                (
                    if st.main_streaming { "⏳ > " } else { "prom> " }.to_string(),
                    st.input.clone(),
                    st.cursor_char,
                    "\x1b[1;36m",
                )
            } else {
                let cur = st.cursor_char.min(st.input.chars().count());
                let mut acc = 0usize;
                let mut line_idx = 0usize;
                let mut col_in = 0usize;
                for (i, ln) in lines.iter().enumerate() {
                    let lc = ln.chars().count();
                    if cur <= acc + lc {
                        line_idx = i;
                        col_in = cur.saturating_sub(acc);
                        break;
                    }
                    acc += lc + 1;
                }
                let lbl = format!("prom[L{}/{}]> ", line_idx + 1, total_l);
                (lbl, lines[line_idx].to_string(), col_in, "\x1b[1;36m")
            }
        }
    };
    let prompt_len = prompt_lbl.chars().count();
    let max_in = cols.saturating_sub(prompt_len + 1).max(8);
    let chars: Vec<char> = shown_line.chars().collect();
    let cur = cur_char.min(chars.len());
    let win_start = if cur >= max_in { cur + 1 - max_in } else { 0 };
    let win_end = (win_start + max_in).min(chars.len());
    let shown: String = chars[win_start..win_end].iter().collect();
    let cursor_col = prompt_len + (cur - win_start) + 1;
    format!("\x1b[{rows};1H{color}{prompt_lbl}\x1b[0m{shown}\x1b[K\x1b[{rows};{cursor_col}H\x1b[?25h")
}

fn tab_strip(st: &AppState, max_w: usize) -> (String, usize) {
    let tabs = [
        (RightTab::Workers, "1:Wrk"),
        (RightTab::Models, "2:Mdl"),
        (RightTab::Plan, "3:Pln"),
        (RightTab::Files, "4:Fil"),
        (RightTab::Macros, "5:Mac"),
        (RightTab::Sessions, "6:Ses"),
        (RightTab::Cua, "7:Cua"),
        (RightTab::Events, "8:Evt"),
    ];
    let mut s = String::new();
    let mut len = 0usize;
    let right_focused = st.pane_focus == FocusPane::Right;
    let reserve = if right_focused && max_w > 16 { 8 } else { 0 };
    let tab_budget = max_w.saturating_sub(reserve);
    let active_bg = if right_focused {
        "\x1b[48;5;33m\x1b[1;37m"
    } else {
        "\x1b[48;5;31m\x1b[1;37m"
    };
    for (t, lbl) in tabs {
        let seg = format!(" {lbl} ");
        let slen = seg.chars().count();
        if len + slen > tab_budget {
            break;
        }
        len += slen;
        if t == st.tab {
            s.push_str(&format!("{active_bg}{seg}\x1b[0m"));
        } else {
            s.push_str(&format!("\x1b[48;5;237m\x1b[38;5;248m{seg}\x1b[0m"));
        }
    }
    if right_focused && len + 8 <= max_w {
        s.push_str("\x1b[48;5;236m\x1b[1;33m [FOCUS]\x1b[0m");
        len += 8;
    }
    (s, len)
}

fn render_frame(st: &AppState, cols: usize, rows: usize) -> String {
    let mut out = String::with_capacity(cols * rows * 2);
    out.push_str("\x1b[?2026h\x1b[?25l");

    let strip_rows = usize::from(st.show_bottom_strip && rows >= 18);
    let content_rows = rows.saturating_sub(4 + strip_rows).max(6);

    // Row 1: Top bar
    let chips = contextual_action_chips(
        !st.last_modified.is_empty(),
        st.persisted_vars.contains_key("LAST_3D"),
        st.persisted_vars.contains_key("LAST_IMG"),
    );
    let key_lbl = if st.api_key.is_some() { "KEY:OK" } else { "KEY:--" };
    let lay_lbl = st.layout.as_str().to_ascii_uppercase();
    let bal_seg = if st.balance_label.is_empty() { String::new() } else { format!(" | {}", st.balance_label) };
    let pwr_seg = read_power_snapshot()
        .map(|p| format!(" | {}", p.compact_label()))
        .unwrap_or_default();
    let inc_seg = if st.incognito { " | INCOG" } else { "" };
    let vpn_seg = if st.vpn_mode != VpnMode::Off { format!(" | VPN:{}", st.vpn_mode.as_str()) } else { String::new() };
    let top_plain = format!(
        " [{lay_lbl}] {key_lbl}{bal_seg}{pwr_seg}{vpn_seg}{inc_seg} | Alt+P:pal Alt+L:lay | [1]{} [2]{} [3]{} [4]{}",
        chips[0].label, chips[1].label, chips[2].label, chips[3].label
    );
    out.push_str(&format!(
        "\x1b[1;1H\x1b[48;5;235m{} {}\x1b[48;5;235m\x1b[38;5;252m{}\x1b[0m\x1b[K",
        pill_mode(st.mode),
        pill_cua(st.cua_policy),
        truncate_chars(&top_plain, cols.saturating_sub(20))
    ));

    let main_spin = if st.main_streaming {
        ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"][st.spinner_tick % 8]
    } else {
        "●"
    };
    let focus_tag = if st.pane_focus == FocusPane::Left { "* " } else { "  " };
    let main_hdr = format!(
        " {main_spin}{focus_tag}MAIN: {} ({}) {:.1}t/s",
        short_model(&st.main_ep.model),
        st.price_for(&st.main_ep),
        st.main_tok_s
    );

    match st.layout {
        LayoutMode::Focus => {
            out.push_str(&format!(
                "\x1b[2;1H\x1b[48;5;236m\x1b[1;36m{}\x1b[0m\x1b[K",
                pad_to(&main_hdr, cols)
            ));
            let inner = cols.saturating_sub(2).max(16);
            let lines = build_main_lines(st, inner);
            let (start, _end) = compute_left_window(st, lines.len(), content_rows);
            for i in 0..content_rows {
                let abs_i = start + i;
                let (c, t) = lines.get(abs_i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let is_cur = st.buf_cursor_active && abs_i == st.buf_cur_line;
                let sel = if st.buf_cursor_active { selection_cols_for_line(st, abs_i, inner) } else { None };
                let cell = render_left_cell_line(c, t, inner, is_cur, st.buf_cur_col, sel);
                out.push_str(&format!("\x1b[{};1H {cell}\x1b[K", 3 + i));
            }
        }
        LayoutMode::Split => {
            let left_w = prom_core::safe_clamp((cols * st.split_pct) / 100, 26, cols.saturating_sub(24).max(10));
            let right_w = cols.saturating_sub(left_w + 1).max(20);
            let inner_l = left_w.saturating_sub(2).max(10);
            let inner_r = right_w.saturating_sub(2).max(10);
            let (tstrip, tlen) = tab_strip(st, right_w);
            out.push_str(&format!(
                "\x1b[2;1H\x1b[48;5;236m\x1b[1;36m{}\x1b[0m\x1b[38;5;240m│\x1b[0m{tstrip}\x1b[48;5;236m{}\x1b[0m\x1b[K",
                pad_to(&main_hdr, left_w),
                " ".repeat(right_w.saturating_sub(tlen))
            ));
            let l_all = build_main_lines(st, inner_l);
            let (start, _end) = compute_left_window(st, l_all.len(), content_rows);
            let r_all = build_inspector_lines(st, inner_r, content_rows);
            for i in 0..content_rows {
                let abs_i = start + i;
                let (lc, lt) = l_all.get(abs_i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let (rc, rt) = r_all.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let is_cur = st.buf_cursor_active && abs_i == st.buf_cur_line;
                let sel = if st.buf_cursor_active { selection_cols_for_line(st, abs_i, inner_l) } else { None };
                let lcell = render_left_cell_line(lc, lt, inner_l, is_cur, st.buf_cur_col, sel);
                out.push_str(&format!(
                    "\x1b[{};1H {lcell} \x1b[38;5;240m│\x1b[0m {rc}{}\x1b[0m\x1b[K",
                    3 + i,
                    pad_to(rt, inner_r)
                ));
            }
        }
        LayoutMode::Wide => {
            let c1 = prom_core::safe_clamp((cols * 42) / 100, 24, cols.saturating_sub(42).max(12));
            let rem = cols.saturating_sub(c1 + 2);
            let c2 = (rem / 2).max(18);
            let c3 = rem.saturating_sub(c2).max(18);
            let (tstrip, tlen) = tab_strip(st, c3);
            out.push_str(&format!(
                "\x1b[2;1H\x1b[48;5;236m\x1b[1;36m{}\x1b[0m\x1b[38;5;240m│\x1b[0m\x1b[48;5;236m\x1b[1;33m{}\x1b[0m\x1b[38;5;240m│\x1b[0m{tstrip}\x1b[48;5;236m{}\x1b[0m\x1b[K",
                pad_to(&main_hdr, c1),
                pad_to(&format!(" WORKERS ({})", st.workers.len()), c2),
                " ".repeat(c3.saturating_sub(tlen))
            ));
            let inner_l = c1.saturating_sub(2).max(8);
            let l_all = build_main_lines(st, inner_l);
            let (start, _end) = compute_left_window(st, l_all.len(), content_rows);
            let w_all = build_workers_lines(st, c2.saturating_sub(2).max(8));
            let r_all = build_inspector_lines(st, c3.saturating_sub(2).max(8), content_rows);
            for i in 0..content_rows {
                let abs_i = start + i;
                let (lc, lt) = l_all.get(abs_i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let (mc, mt) = w_all.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let (rc, rt) = r_all.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let is_cur = st.buf_cursor_active && abs_i == st.buf_cur_line;
                let sel = if st.buf_cursor_active { selection_cols_for_line(st, abs_i, inner_l) } else { None };
                let lcell = render_left_cell_line(lc, lt, inner_l, is_cur, st.buf_cur_col, sel);
                out.push_str(&format!(
                    "\x1b[{};1H {lcell} \x1b[38;5;240m│\x1b[0m {mc}{}\x1b[0m \x1b[38;5;240m│\x1b[0m {rc}{}\x1b[0m\x1b[K",
                    3 + i,
                    pad_to(mt, c2.saturating_sub(2).max(8)),
                    pad_to(rt, c3.saturating_sub(2).max(8))
                ));
            }
        }
        LayoutMode::Quad => {
            let left_w = prom_core::safe_clamp((cols * st.split_pct) / 100, 26, cols.saturating_sub(24).max(10));
            let right_w = cols.saturating_sub(left_w + 1).max(20);
            let inner_l = left_w.saturating_sub(2).max(10);
            let inner_r = right_w.saturating_sub(2).max(10);
            let top_h = (content_rows * 62 / 100).max(4);
            let bot_h = content_rows.saturating_sub(top_h + 1).max(2);

            out.push_str(&format!(
                "\x1b[2;1H\x1b[48;5;236m\x1b[1;36m{}\x1b[0m\x1b[38;5;240m│\x1b[0m\x1b[48;5;236m\x1b[1;33m{}\x1b[0m\x1b[K",
                pad_to(&main_hdr, left_w),
                pad_to(&format!(" WORKERS ({})", st.workers.len()), right_w),
            ));
            let l_all = build_main_lines(st, inner_l);
            let (start, _end) = compute_left_window(st, l_all.len(), top_h);
            let w_all = build_workers_lines(st, inner_r);
            for i in 0..top_h {
                let abs_i = start + i;
                let (lc, lt) = l_all.get(abs_i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let (rc, rt) = w_all.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let is_cur = st.buf_cursor_active && abs_i == st.buf_cur_line;
                let sel = if st.buf_cursor_active { selection_cols_for_line(st, abs_i, inner_l) } else { None };
                let lcell = render_left_cell_line(lc, lt, inner_l, is_cur, st.buf_cur_col, sel);
                out.push_str(&format!(
                    "\x1b[{};1H {lcell} \x1b[38;5;240m│\x1b[0m {rc}{}\x1b[0m\x1b[K",
                    3 + i,
                    pad_to(rt, inner_r)
                ));
            }
            let mid_row = 3 + top_h;
            let (tstrip, tlen) = tab_strip(st, right_w);
            out.push_str(&format!(
                "\x1b[{mid_row};1H\x1b[48;5;236m\x1b[1;35m{}\x1b[0m\x1b[38;5;240m┼\x1b[0m{tstrip}\x1b[48;5;236m{}\x1b[0m\x1b[K",
                pad_to(&format!(" PLAN ({}) & EVENTS ({})", st.plan.len(), st.events.len()), left_w),
                " ".repeat(right_w.saturating_sub(tlen))
            ));
            let mut bl: Vec<(&str, String)> = Vec::new();
            for p in st.plan.iter().take(3) {
                bl.push(("\x1b[1;32m", format!("{} {}", p.status.symbol(), p.title)));
            }
            for e in st.events.iter().rev().take(bot_h) {
                bl.push(("\x1b[38;5;110m", format!("• {e}")));
            }
            let r_all = build_inspector_lines(st, inner_r, bot_h);
            for i in 0..bot_h {
                let (lc, lt) = bl.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                let (rc, rt) = r_all.get(i).map(|(c, t)| (*c, t.as_str())).unwrap_or(("", ""));
                out.push_str(&format!(
                    "\x1b[{};1H {lc}{}\x1b[0m \x1b[38;5;240m│\x1b[0m {rc}{}\x1b[0m\x1b[K",
                    mid_row + 1 + i,
                    pad_to(lt, inner_l),
                    pad_to(rt, inner_r)
                ));
            }
        }
    }

    // Optional collapsible bottom strip (plan progress, pins, $VARS, thoughts flag)
    if strip_rows == 1 {
        let strip_row = rows.saturating_sub(2);
        let done = st.plan.iter().filter(|p| p.status == PlanStatus::Done).count();
        let last_ev = st.events.last().map(String::as_str).unwrap_or("-");
        let info = format!(
            " plan {done}/{} | pins {} | vars {} | undo {} | kit:{} | rsn:{} | auto:{} | bwrap:{} | split:{}% | {}",
            st.plan.len(),
            st.pins.len(),
            st.persisted_vars.len(),
            st.undo.len(),
            st.toolbox.as_str(),
            st.reasoning.as_str(),
            st.autonomy.as_str(),
            st.sandbox_mode.as_str(),
            st.split_pct,
            last_ev
        );
        out.push_str(&format!(
            "\x1b[{strip_row};1H\x1b[48;5;234m\x1b[38;5;245m{}\x1b[0m\x1b[K",
            truncate_chars(&info, cols.saturating_sub(1))
        ));
    }

    // Status row
    let status_row = rows.saturating_sub(1);
    let mode_badge = st.input_mode.badge();
    let badge = pill_badge(st.main_ep.privacy_badge());
    let run_info = if st.main_streaming {
        format!("streaming (Esc cancel) | TTFT {:.0}ms", st.main_ttft_ms)
    } else if st.active_workers() > 0 {
        format!("{} worker(s) streaming", st.active_workers())
    } else if let Some(p) = st.pending_normal {
        format!("pending '{p}...'")
    } else {
        st.status_toast.clone()
    };
    out.push_str(&format!(
        "\x1b[{status_row};1H{mode_badge}\x1b[48;5;235m {badge}\x1b[48;5;235m\x1b[38;5;250m {}\x1b[0m\x1b[K",
        truncate_chars(&run_info, cols.saturating_sub(18))
    ));

    // Centered floating Command Palette overlay
    if st.input_mode == InputMode::Palette {
        let filtered = filter_palette(&st.palette_items, &st.palette_query);
        let box_w = cols.saturating_sub(12).clamp(20, 86);
        let max_items = rows.saturating_sub(10).clamp(3, 14);
        let box_h = max_items + 3;
        let x0 = (cols.saturating_sub(box_w) / 2).max(2);
        let y0 = (rows.saturating_sub(box_h) / 2).max(3);
        let hdr = format!(" Command Palette ({} · Enter run · Esc close) ", filtered.len());
        let top_fill = box_w.saturating_sub(hdr.chars().count() + 3);
        out.push_str(&format!(
            "\x1b[{y0};{x0}H\x1b[48;5;234m\x1b[38;5;39m╭─\x1b[1;37m{hdr}\x1b[0m\x1b[48;5;234m\x1b[38;5;39m{}╮\x1b[0m",
            "─".repeat(top_fill)
        ));
        let q_row = y0 + 1;
        out.push_str(&format!(
            "\x1b[{q_row};{x0}H\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m\x1b[48;5;236m\x1b[1;33m > {}\x1b[0m\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m",
            pad_to(&st.palette_query, box_w.saturating_sub(5))
        ));
        let cur = st.palette_cursor.min(filtered.len().saturating_sub(1));
        let off = cur.saturating_sub(max_items / 2);
        for row_i in 0..max_items {
            let ry = y0 + 2 + row_i;
            if let Some(item) = filtered.get(off + row_i) {
                let selected = (off + row_i) == cur;
                let bg = if selected { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[48;5;234m\x1b[38;5;252m" };
                let line = format!("[{:<7}] {}  {}", item.category, item.title, item.command);
                out.push_str(&format!(
                    "\x1b[{ry};{x0}H\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m{bg} {}\x1b[0m\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m",
                    pad_to(&line, box_w.saturating_sub(3))
                ));
            } else {
                out.push_str(&format!(
                    "\x1b[{ry};{x0}H\x1b[48;5;234m\x1b[38;5;39m│{}\x1b[38;5;39m│\x1b[0m",
                    " ".repeat(box_w.saturating_sub(2))
                ));
            }
        }
        let bot = y0 + 2 + max_items;
        out.push_str(&format!(
            "\x1b[{bot};{x0}H\x1b[48;5;234m\x1b[38;5;39m╰{}╯\x1b[0m",
            "─".repeat(box_w.saturating_sub(2))
        ));
    }

    // Floating Tab completion popup anchored just above the status/input rows
    if !st.completions.is_empty() && matches!(st.input_mode, InputMode::Insert | InputMode::Command) {
        let shown = st.completions.len().min(8);
        let box_w = cols.saturating_sub(6).clamp(20, 72);
        let top_y = rows.saturating_sub(shown + 3).max(3);
        let x0 = 3usize;
        let hdr = format!(" Tab ({}/{}) · Tab/↑/↓ cycle · Esc close ", st.completion_idx + 1, st.completions.len());
        let top_fill = box_w.saturating_sub(hdr.chars().count() + 3);
        out.push_str(&format!(
            "\x1b[{top_y};{x0}H\x1b[48;5;234m\x1b[38;5;39m╭─\x1b[1;36m{hdr}\x1b[0m\x1b[48;5;234m\x1b[38;5;39m{}╮\x1b[0m",
            "─".repeat(top_fill)
        ));
        let off = st.completion_idx.saturating_sub(shown / 2);
        for i in 0..shown {
            let ry = top_y + 1 + i;
            if let Some(c) = st.completions.get(off + i) {
                let sel = (off + i) == st.completion_idx;
                let bg = if sel { "\x1b[48;5;24m\x1b[1;37m" } else { "\x1b[48;5;234m\x1b[38;5;252m" };
                let line = format!("{:<26} {}", truncate_chars(&c.display, 26), c.hint);
                out.push_str(&format!(
                    "\x1b[{ry};{x0}H\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m{bg} {}\x1b[0m\x1b[48;5;234m\x1b[38;5;39m│\x1b[0m",
                    pad_to(&line, box_w.saturating_sub(3))
                ));
            }
        }
        let bot_y = top_y + 1 + shown;
        out.push_str(&format!(
            "\x1b[{bot_y};{x0}H\x1b[48;5;234m\x1b[38;5;39m╰{}╯\x1b[0m",
            "─".repeat(box_w.saturating_sub(2))
        ));
    }

    out.push_str(&format_input_row(st, cols, rows));
    out.push_str("\x1b[?2026l");
    if let Some((lbl, pw, ph, rgb)) = &st.kitty_inline_preview {
        let pcols = (cols / 3).clamp(18, 44) as u16;
        let prows = (rows / 3).clamp(6, 14) as u16;
        let px = 3u16;
        let py = 3u16;
        let top_bar = format!(" Kitty: {} (Esc /preview clear) ", truncate_chars(lbl, pcols as usize));
        out.push_str(&format!("\x1b[{py};{px}H\x1b[48;5;24m\x1b[1;37m{}\x1b[0m", pad_to(&top_bar, pcols as usize)));
        if supports_kitty() {
            out.push_str(&emit_kitty_rgb_at(rgb, *pw, *ph, 9001, 1, pcols, prows, py + 1, px));
        }
    }
    out
}

fn spawn_main_turn(
    st: &mut AppState,
    client: LlmClient,
    tx: mpsc::UnboundedSender<UiMsg>,
    prompt: String,
) {
    if st.main_streaming {
        st.toast("Main busy (Esc cancels, or /ask runs a parallel worker).", false);
        return;
    }
    let (mut effective_prompt, attached) = expand_at_files(&prompt, &st.cwd, 4000);
    if !attached.is_empty() {
        st.log_event(format!("attached {}", attached.join(", ")));
    }
    if !st.pins.is_empty() {
        let mut pin_blocks = Vec::new();
        for p in st.pins.iter().take(4) {
            if let Ok((lbl, snip)) = read_file_slice(p, &st.cwd, 1800) {
                pin_blocks.push(format!("### Pinned `{lbl}`\n```\n{snip}```"));
            }
        }
        if !pin_blocks.is_empty() {
            effective_prompt.push_str("\n\nPinned context:\n");
            effective_prompt.push_str(&pin_blocks.join("\n\n"));
        }
    }

    st.transcript.push(MainEntry {
        role: "user",
        text: prompt.clone(),
        thinking: String::new(),
    });
    st.transcript.push(MainEntry {
        role: "assistant",
        text: String::new(),
        thinking: String::new(),
    });
    st.main_streaming = true;
    st.main_tok_s = 0.0;
    st.main_ttft_ms = 0.0;
    st.main_scroll = 0;
    st.full_dirty = true;
    st.push_osd(&format!("Main: {}", truncate_chars(&prompt, 64)));

    let (cancel_tx, mut cancel_rx) = watch::channel(false);
    st.cancel_tx = Some(cancel_tx);

    let ep = st.main_ep.clone();
    let mut msgs = st.msgs.clone();
    for img_p in extract_img_refs(&prompt, &st.cwd) {
        if let Ok(bytes) = std::fs::read(&img_p) {
            st.log_event(format!("img:{}", img_p.display()));
            msgs.push(ChatMessage::user_with_png_b64(
                format!("Attached image `{}`", img_p.display()),
                &STANDARD.encode(&bytes),
            ));
        }
    }
    if let Some((topic, step_n)) = &mut st.teach_session {
        *step_n += 1;
        effective_prompt.push_str(&format!(
            "\n\n[Teach Session `{topic}` Step {step_n}]: Evaluate the user's answer/understanding concisely, correct mistakes if any, and pose either the next step or mark [TEACH_COMPLETE] when mastered."
        ));
    } else if st.teach_lens != "off" && !msgs.is_empty() {
        effective_prompt.push_str(&format!("\n\n[Teach lens={}]: briefly explain key design choices.", st.teach_lens));
    }
    let saved_vars = st.persisted_vars.clone();
    let cwd = st.cwd.clone();
    let sandbox_bwrap = st.sandbox_bwrap;
    let sandbox_mode = st.sandbox_mode;
    let toolbox = st.toolbox;
    let undo_in = st.undo.clone();
    let max_steps = st.max_steps;
    let policy = st.cua_policy;
    let autonomy = st.autonomy;
    let incognito = st.incognito;
    let mcp = st.mcp.clone();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let (app_tx, mut app_rx) = mpsc::unbounded_channel::<ApprovalRequest>();

    let tx_fwd = tx.clone();
    tokio::spawn(async move {
        while let Some(ev) = ev_rx.recv().await {
            let _ = tx_fwd.send(UiMsg::MainEvent(ev));
        }
    });
    let tx_app = tx.clone();
    tokio::spawn(async move {
        while let Some(req) = app_rx.recv().await {
            let _ = tx_app.send(UiMsg::ApprovalPrompt(req));
        }
    });

    tokio::spawn(async move {
        let mut rt = AgentRuntime::new(policy);
        rt.cwd = cwd;
        rt.sandbox_bwrap = sandbox_bwrap;
        rt.sandbox_mode = sandbox_mode;
        rt.toolbox = toolbox;
        rt.autonomy = autonomy;
        rt.undo = undo_in;
        rt.incognito = incognito;
        rt.mcp = mcp;
        rt.approval_tx = Some(app_tx);
        for (k, v) in saved_vars {
            let _ = rt.vars.set(&k, &v);
        }
        let res = rt
            .run_chat_turn_stream(
                &client,
                &ep,
                &mut msgs,
                &effective_prompt,
                max_steps,
                false,
                Some(&ev_tx),
                Some(&mut cancel_rx),
            )
            .await;
        drop(ev_tx);
        match res {
            Ok(turn) => {
                let _ = tx.send(UiMsg::MainDone {
                    msgs,
                    vars: turn.vars,
                    undo: rt.undo,
                    files_modified: turn.files_modified,
                    elapsed_ms: turn.stats.elapsed_ms,
                    tok_per_s: turn.stats.tok_per_s,
                    cancelled: turn.stats.cancelled,
                    err: None,
                });
            }
            Err(e) => {
                let _ = tx.send(UiMsg::MainDone {
                    msgs,
                    vars: BTreeMap::new(),
                    undo: rt.undo,
                    files_modified: Vec::new(),
                    elapsed_ms: 0.0,
                    tok_per_s: 0.0,
                    cancelled: false,
                    err: Some(e.to_string()),
                });
            }
        }
    });
}

fn spawn_worker(
    st: &mut AppState,
    client: LlmClient,
    tx: mpsc::UnboundedSender<UiMsg>,
    ep: LlmEndpoint,
    prompt: String,
) {
    let id = st.next_worker_id;
    st.next_worker_id += 1;
    let price = st.price_for(&ep);
    st.workers.push(WorkerSlot {
        id,
        model: ep.model.clone(),
        badge: ep.privacy_badge(),
        price,
        prompt_preview: truncate_chars(&prompt, 64),
        output: String::new(),
        status: "RUN".to_string(),
        tok_per_s: 0.0,
    });
    if st.workers.len() > 24 {
        st.workers.remove(0);
    }
    if st.layout == LayoutMode::Split {
        st.tab = RightTab::Workers;
    }
    st.log_event(format!("worker #{id} -> {}", short_model(&ep.model)));
    st.full_dirty = true;
    st.push_osd(&format!("Worker #{id} ({})", short_model(&ep.model)));

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let tx_fwd = tx.clone();
    tokio::spawn(async move {
        while let Some(ev) = ev_rx.recv().await {
            let _ = tx_fwd.send(UiMsg::WorkerEvent { id, ev });
        }
    });

    let active_kit = st.toolbox.as_str().to_string();
    tokio::spawn(async move {
        let msgs = vec![
            ChatMessage::text(
                "system",
                format!(
                    "You are a fast parallel side-worker inside Prometheus Live (active toolbox scope: {active_kit}). Answer concisely within bounded context."
                ),
            ),
            ChatMessage::text("user", prompt),
        ];
        let res = client.chat_completion_stream(&ep, &msgs, &[], Some(&ev_tx), None).await;
        drop(ev_tx);
        match res {
            Ok((_m, stats)) => {
                let _ = tx.send(UiMsg::WorkerDone { id, elapsed_ms: stats.elapsed_ms, tok_per_s: stats.tok_per_s, err: None });
            }
            Err(e) => {
                let _ = tx.send(UiMsg::WorkerDone { id, elapsed_ms: 0.0, tok_per_s: 0.0, err: Some(e.to_string()) });
            }
        }
    });
}

fn spawn_shell(tx: mpsc::UnboundedSender<UiMsg>, cwd: PathBuf, cmd: String) {
    let label = cmd.clone();
    tokio::spawn(async move {
        let out = tokio::process::Command::new("sh")
            .args(["-c", &cmd])
            .current_dir(cwd)
            .output()
            .await;
        match out {
            Ok(o) => {
                let mut text = String::from_utf8_lossy(&o.stdout).to_string();
                let err = String::from_utf8_lossy(&o.stderr);
                if !err.trim().is_empty() {
                    text.push_str(&err);
                }
                let raw = text.trim();
                let compressed = prom_agent::compress_cli_output(raw, 900);
                let _ = tx.send(UiMsg::CmdDone {
                    label,
                    output: compressed,
                    ok: o.status.success(),
                });
            }
            Err(e) => {
                let _ = tx.send(UiMsg::CmdDone { label, output: e.to_string(), ok: false });
            }
        }
    });
}

fn run_macro_by_name(st: &mut AppState, client: &LlmClient, tx: &mpsc::UnboundedSender<UiMsg>, name: &str) {
    let Some(spec) = st.macros.iter().find(|m| m.name.eq_ignore_ascii_case(name)).cloned() else {
        st.toast(format!("Unknown macro '{name}'. Run /macros to list."), false);
        return;
    };
    st.log_event(format!("macro {}", spec.name));
    st.toast(format!("Running macro '{}' ({} steps)...", spec.name, spec.steps.len()), true);
    for step in spec.steps {
        match step {
            MacroStep::Osd { text } => {
                st.cua_log.push(format!("OSD: {text}"));
                if st.osd_enabled {
                    push_osd_toast(&text, 2500);
                }
            }
            MacroStep::Prompt { text, target, model } => {
                if target.eq_ignore_ascii_case("worker") {
                    let ep = model.as_deref().map(|m| st.resolve_endpoint_spec(m)).unwrap_or_else(|| st.worker_ep.clone());
                    spawn_worker(st, client.clone(), tx.clone(), ep, text);
                } else {
                    if let Some(m) = model.as_deref() {
                        st.main_ep = st.resolve_endpoint_spec(m);
                    }
                    spawn_main_turn(st, client.clone(), tx.clone(), text);
                }
            }
            MacroStep::Cua { action } => match serde_json::from_value::<CuaAction>(action) {
                Ok(act) => match execute_cua_action(&act, st.cua_policy) {
                    Ok(res) => st.cua_log.push(truncate_chars(&res.to_string(), 110)),
                    Err(e) => st.cua_log.push(format!("ERR: {e}")),
                },
                Err(e) => st.cua_log.push(format!("bad CUA JSON: {e}")),
            },
            MacroStep::Cmd { cmd, gpu: _ } => spawn_shell(tx.clone(), st.cwd.clone(), cmd),
            MacroStep::View { glb, shader } => pop_viewer(st, &glb, &shader),
            MacroStep::Wait { ms } => st.cua_log.push(format!("wait {ms}ms")),
        }
    }
    st.full_dirty = true;
}

fn pop_viewer(st: &mut AppState, glb: &str, shader: &str) {
    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "prom".to_string());
    match spawn_detached_terminal(&format!("Prometheus 3D — {glb}"), &[exe, "view".into(), glb.into(), "--shader".into(), shader.into()]) {
        Ok(via) => {
            let msg = format!("Spawned live 3D viewer ({via}): {glb}");
            st.cua_log.push(msg.clone());
            st.log_event(msg.clone());
            st.toast(msg, true);
        }
        Err(e) => st.toast(format!("viewer spawn failed: {e}"), false),
    }
}

fn set_layout(st: &mut AppState, next: LayoutMode) {
    if st.layout != next {
        st.prev_layout = st.layout;
        st.layout = next;
    }
    st.log_event(format!("layout -> {}", next.as_str()));
    st.toast(format!("Layout -> {} (Alt+L cycles, Alt+Z zooms, Alt+-/= resizes)", next.as_str()), false);
}

fn char_prefix(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn byte_range_for_chars(s: &str, start_c: usize, end_c: usize) -> (usize, usize) {
    let sb = s.char_indices().nth(start_c).map(|(i, _)| i).unwrap_or(s.len());
    let eb = s.char_indices().nth(end_c).map(|(i, _)| i).unwrap_or(s.len());
    (sb, eb)
}

fn close_comp(st: &mut AppState) {
    st.completions.clear();
    st.comp_open = false;
    st.comp_replace_len = 0;
    st.comp_selected = false;
    st.completion_idx = 0;
}

fn apply_comp_token(st: &mut AppState, token: &str) {
    let t_chars = token.chars().count();
    if st.input_mode == InputMode::Command {
        let end_c = st.ex_cursor.min(st.ex_buf.chars().count());
        let start_c = end_c.saturating_sub(st.comp_replace_len);
        let (sb, eb) = byte_range_for_chars(&st.ex_buf, start_c, end_c);
        st.ex_buf.replace_range(sb..eb, token);
        st.ex_cursor = start_c + t_chars;
        st.comp_replace_len = t_chars;
        st.input_dirty = true;
    } else {
        let end_c = st.cursor_char.min(st.input.chars().count());
        let start_c = end_c.saturating_sub(st.comp_replace_len);
        let (sb, eb) = byte_range_for_chars(&st.input, start_c, end_c);
        st.input.replace_range(sb..eb, token);
        st.cursor_char = start_c + t_chars;
        st.comp_replace_len = t_chars;
        st.input_dirty = true;
    }
}

fn refresh_comp_menu(st: &mut AppState) {
    if !st.comp_open {
        return;
    }
    let force_colon = st.input_mode == InputMode::Command;
    let before = if force_colon {
        char_prefix(&st.ex_buf, st.ex_cursor)
    } else {
        char_prefix(&st.input, st.cursor_char)
    };
    if let Some(ctx) = extract_comp_context(&before, force_colon, &st.models, &st.macros, &st.cwd) {
        st.completions = ctx.candidates;
        st.comp_replace_len = ctx.replace_len;
        st.completion_idx = 0;
        st.comp_selected = false;
        st.full_dirty = true;
    } else {
        close_comp(st);
        st.full_dirty = true;
    }
}

fn cycle_tab_completion(st: &mut AppState, forward: bool) {
    if st.completions.is_empty() {
        return;
    }
    st.completion_idx = if !st.comp_selected {
        if forward { 0 } else { st.completions.len() - 1 }
    } else if forward {
        (st.completion_idx + 1) % st.completions.len()
    } else if st.completion_idx == 0 {
        st.completions.len() - 1
    } else {
        st.completion_idx - 1
    };
    st.comp_selected = true;
    let repl = st.completions[st.completion_idx].replacement.clone();
    apply_comp_token(st, &repl);
    st.full_dirty = true;
}

fn trigger_tab_completion(st: &mut AppState) -> bool {
    if st.comp_open && !st.completions.is_empty() {
        cycle_tab_completion(st, true);
        return true;
    }
    let force_colon = st.input_mode == InputMode::Command;
    let before = if force_colon {
        char_prefix(&st.ex_buf, st.ex_cursor)
    } else {
        char_prefix(&st.input, st.cursor_char)
    };
    let Some(ctx) = extract_comp_context(&before, force_colon, &st.models, &st.macros, &st.cwd) else {
        return false;
    };
    st.comp_replace_len = ctx.replace_len;
    if ctx.candidates.len() == 1 {
        let only = ctx.candidates[0].replacement.clone();
        apply_comp_token(st, &only);
        close_comp(st);
        st.full_dirty = true;
        return true;
    }
    st.completions = ctx.candidates;
    st.completion_idx = 0;
    st.comp_open = true;
    if let Some(lcp) = common_completion_prefix(&st.completions)
        && lcp.chars().count() > ctx.prefix.chars().count()
    {
        apply_comp_token(st, &lcp);
        st.comp_selected = false;
    } else {
        let first = st.completions[0].replacement.clone();
        apply_comp_token(st, &first);
        st.comp_selected = true;
    }
    st.full_dirty = true;
    true
}

fn handle_command(st: &mut AppState, client: &LlmClient, tx: &mpsc::UnboundedSender<UiMsg>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    st.history.push(trimmed.to_string());
    st.history_idx = None;
    if st.history.len() > 200 {
        st.history.remove(0);
    }
    if !trimmed.starts_with('/') {
        spawn_main_turn(st, client.clone(), tx.clone(), trimmed.to_string());
        return;
    }
    let (cmd, rest) = match trimmed.split_once(' ') {
        Some((c, r)) => (c, r.trim()),
        None => (trimmed, ""),
    };

    match cmd {
        "/quit" | "/exit" => {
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
        "/cancel" | "/stop" => {
            if let Some(ctx) = &st.cancel_tx {
                let _ = ctx.send(true);
                st.toast("Cancelling active turn...", false);
            } else {
                st.toast("Nothing running.", false);
            }
        }
        "/clear" => {
            st.transcript.clear();
            st.main_scroll = 0;
            st.toast("Cleared scrollback (context preserved; /new resets context).", false);
        }
        "/new" => {
            if st.msgs.len() > 2 && !st.incognito {
                let _ = st.save_current_session(None);
            }
            st.session_id = new_session_id();
            st.session_title = "live".into();
            st.created_ts = unix_now_secs();
            let mut rt = AgentRuntime::new(st.cua_policy);
            rt.cwd = st.cwd.clone();
            rt.incognito = st.incognito;
            st.msgs = vec![ChatMessage::text("system", rt.build_immutable_system_prompt("chat"))];
            st.transcript.clear();
            st.plan.clear();
            st.main_scroll = 0;
            st.toast("Started fresh conversation (previous saved).", false);
        }
        "/reset" => {
            st.msgs = vec![ChatMessage::text("system", AgentRuntime::default_system_prompt())];
            st.transcript.clear();
            st.persisted_vars.clear();
            st.pins.clear();
            st.plan.clear();
            st.workers.clear();
            st.main_scroll = 0;
            st.toast("Full session reset.", false);
        }
        "/save" => {
            if let Some(after_md) = rest.strip_prefix("--md") {
                let target_p = if after_md.trim().is_empty() {
                    prom_core::default_sessions_dir().join(format!("export_{}.md", unix_now_secs()))
                } else {
                    let t = after_md.trim();
                    if t.starts_with('/') { PathBuf::from(t) } else { st.cwd.join(t) }
                };
                let mut md = format!("# {}\n\n", st.session_title);
                for entry in &st.transcript {
                    let clean_txt = prom_agent::scrub_sensitive_text(&entry.text);
                    md.push_str(&format!("## {}\n\n{}\n\n", entry.role.to_ascii_uppercase(), clean_txt));
                }
                match prom_core::atomic_write_bytes(&target_p, md.as_bytes()) {
                    Ok(()) => st.toast(format!("Exported Markdown transcript -> {}", target_p.display()), false),
                    Err(e) => st.toast(format!("export error: {e}"), false),
                }
            } else {
                match st.save_current_session(if rest.is_empty() { None } else { Some(rest) }) {
                    Ok(p) => st.toast(format!("Saved session -> {}", p.display()), false),
                    Err(e) => st.toast(format!("save error: {e}"), false),
                }
            }
        }
        "/resume" => {
            let target = if rest.is_empty() { "latest" } else { rest };
            match st.apply_resume(target) {
                Ok(()) => st.toast(format!("Resumed session '{}'.", st.session_title), false),
                Err(e) => st.toast(format!("resume error: {e}"), false),
            }
        }
        "/compact" => {
            if st.msgs.len() <= 4 {
                st.toast("Nothing to compact.", false);
            } else {
                let keep_from = st.msgs.len().saturating_sub(4);
                let dropped = keep_from.saturating_sub(1);
                let transcript_slice: String = st.msgs[1..keep_from]
                    .iter()
                    .filter_map(|m| {
                        let txt = m.content.as_ref().and_then(|v| v.as_str())?;
                        Some(format!("{}: {}", m.role, truncate_chars(txt, 260)))
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let prompt = format!(
                    "Summarize these {dropped} conversation turns into <=8 concise bullet points preserving files, decisions, constraints, and open tasks:\n\n{transcript_slice}"
                );
                let ep = if st.worker_ep.model.is_empty() { st.main_ep.clone() } else { st.worker_ep.clone() };
                let cl = client.clone();
                let tx_c = tx.clone();
                st.toast(format!("Summarizing {dropped} turns with {}...", short_model(&ep.model)), false);
                tokio::spawn(async move {
                    let req = vec![
                        ChatMessage::text("system", "You are a concise engineering summarizer."),
                        ChatMessage::text("user", prompt),
                    ];
                    let summary = match cl.chat_completion_stream(&ep, &req, &[], None, None).await {
                        Ok((rep, _)) => rep
                            .content
                            .as_ref()
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("[Compacted {dropped} earlier messages to save context.]")),
                        _ => format!("[Compacted {dropped} earlier messages to save context.]"),
                    };
                    let _ = tx_c.send(UiMsg::Compacted { dropped, summary });
                });
            }
        }
        "/layout" => {
            if rest.is_empty() {
                set_layout(st, st.layout.next());
            } else {
                set_layout(st, LayoutMode::parse(rest));
            }
        }
        "/zoom" | "/focus" => {
            let next = if st.layout == LayoutMode::Focus { st.prev_layout } else { LayoutMode::Focus };
            set_layout(st, next);
        }
        "/panel" => match rest.to_ascii_lowercase().as_str() {
            "off" | "hide" => set_layout(st, LayoutMode::Focus),
            "on" | "show" => set_layout(st, LayoutMode::Split),
            "reset" => {
                st.split_pct = 56;
                st.show_bottom_strip = true;
                set_layout(st, LayoutMode::Split);
            }
            _ => {
                let next = if st.layout == LayoutMode::Focus { st.prev_layout } else { LayoutMode::Focus };
                set_layout(st, next);
            }
        },
        "/split" => {
            if let Ok(pct) = rest.parse::<usize>() {
                st.split_pct = pct.clamp(25, 80);
                st.toast(format!("Main split -> {}%", st.split_pct), false);
            } else {
                st.toast(format!("Split is {}% (/split 25..80 or Alt+-/=)", st.split_pct), false);
            }
        }
        "/bottom" => {
            st.show_bottom_strip = !st.show_bottom_strip;
            st.toast(format!("Bottom strip -> {}", if st.show_bottom_strip { "ON" } else { "OFF" }), false);
        }
        "/thoughts" => {
            st.show_thoughts = match rest {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => !st.show_thoughts,
            };
            st.persist_ui_settings();
            st.toast(format!("Thoughts -> {}", if st.show_thoughts { "ON" } else { "OFF" }), false);
        }
        "/verbose" => {
            st.verbose_tools = match rest {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => !st.verbose_tools,
            };
            st.persist_ui_settings();
            st.toast(format!("Verbose tools -> {}", if st.verbose_tools { "ON" } else { "OFF" }), false);
        }
        "/power" => {
            let out = run_power_cmd(rest);
            st.transcript.push(MainEntry { role: "sys", text: out, thinking: String::new() });
            st.full_dirty = true;
        }
        "/sandbox" => {
            if rest.is_empty() || rest.eq_ignore_ascii_case("status") {
                st.toast(
                    format!(
                        "Sandbox={} (bwrap={} docker={} podman={})",
                        st.sandbox_mode.as_str(),
                        is_bwrap_available(),
                        is_container_available("docker"),
                        is_container_available("podman")
                    ),
                    false,
                );
            } else {
                let parsed = if rest.eq_ignore_ascii_case("on") || rest.eq_ignore_ascii_case("true") {
                    SandboxMode::Bwrap
                } else {
                    SandboxMode::parse(rest)
                };
                match parsed {
                    SandboxMode::Bwrap if !is_bwrap_available() => {
                        st.toast("bwrap binary not installed on PATH.", false);
                    }
                    mode if mode.container_runtime().map(|(rt, _)| !is_container_available(rt)).unwrap_or(false) => {
                        st.toast(format!("Container runtime for '{}' not installed on PATH.", mode.as_str()), false);
                    }
                    mode => {
                        st.sandbox_mode = mode;
                        st.sandbox_bwrap = mode == SandboxMode::Bwrap;
                        st.persist_ui_settings();
                        st.toast(format!("Sandbox -> {}", mode.as_str()), true);
                    }
                }
            }
            st.full_dirty = true;
        }
        "/autonomy" => {
            if rest.is_empty() {
                st.toast(format!("Autonomy: {}", st.autonomy.as_str()), false);
            } else {
                st.autonomy = AutonomyMode::parse(rest);
                st.persist_ui_settings();
                st.toast(format!("Autonomy -> {}", st.autonomy.as_str()), false);
            }
        }
        "/auto-test" => {
            st.auto_test = match rest {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => !st.auto_test,
            };
            st.persist_ui_settings();
            st.toast(format!("Auto-test -> {}", if st.auto_test { "ON" } else { "OFF" }), false);
        }
        "/reasoning" => {
            if rest.is_empty() {
                st.toast(format!("Reasoning effort: {}", st.reasoning.as_str()), false);
            } else {
                st.reasoning = ReasoningEffort::parse(rest);
                st.main_ep.reasoning_effort = st.reasoning.api_value().map(str::to_string);
                st.persist_ui_settings();
                st.toast(format!("Reasoning -> {}", st.reasoning.as_str()), false);
            }
        }
        "/toolbox" => {
            if rest.is_empty() {
                st.toast(format!("Toolbox: {}", st.toolbox.as_str()), false);
            } else {
                st.toolbox = ToolboxKit::parse(rest);
                st.persist_ui_settings();
                st.toast(format!("Toolbox -> {}", st.toolbox.as_str()), false);
            }
        }
        "/incognito" => {
            st.incognito = match rest {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => !st.incognito,
            };
            st.toast(format!("Incognito (amnesic) -> {}", if st.incognito { "ON" } else { "OFF" }), false);
        }
        "/undo" => {
            if rest.eq_ignore_ascii_case("list") {
                let items = st.undo.list();
                let txt = if items.is_empty() { "No file checkpoints yet.".into() } else { items.join("\n") };
                st.transcript.push(MainEntry { role: "sys", text: txt, thinking: String::new() });
                st.full_dirty = true;
            } else if let Ok(n) = rest.trim().parse::<usize>() {
                match st.undo.restore_index(n) {
                    Ok(m) => st.toast(m, false),
                    Err(e) => st.toast(format!("undo error: {e}"), false),
                }
            } else {
                match st.undo.restore_last() {
                    Ok(m) => st.toast(m, false),
                    Err(e) => st.toast(format!("undo error: {e}"), false),
                }
            }
        }
        "/commit" => {
            let msg = run_commit_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/worktree" => {
            let msg = run_worktree_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/codemap" => {
            let msg = run_codemap_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/prior-art" => {
            let trimmed = rest.trim();
            let low = trimmed.to_ascii_lowercase();
            if low.starts_with("so ") || low.starts_with("gh ") || low.starts_with("all ") {
                let q = trimmed.to_string();
                let cwd = st.cwd.clone();
                let cl = client.clone();
                let key = st.api_key.clone();
                let tx_pa = tx.clone();
                st.toast(format!("Searching prior-art ({})...", q.split_whitespace().next().unwrap_or("web")), false);
                tokio::spawn(async move {
                    let output = run_prior_art_async(&q, &cwd, &cl, key.as_deref()).await;
                    let _ = tx_pa.send(UiMsg::CmdDone {
                        label: format!("prior-art {q}"),
                        output,
                        ok: true,
                    });
                });
            } else {
                let msg = run_prior_art_cmd(rest, &st.cwd);
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            }
        }
        "/teach" => {
            let low = rest.to_ascii_lowercase();
            let head = low.split_whitespace().next().unwrap_or("");
            if matches!(head, "kg" | "due" | "path" | "review" | "learn") {
                let msg = run_teach_kg_cmd(rest);
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            } else if low == "stop" || low == "end" {
                st.teach_session = None;
                st.teach_lens = "off".into();
                st.toast("Ended interactive teach session.", false);
            } else if let Some(topic) = rest.strip_prefix("session").map(str::trim) {
                if topic.is_empty() {
                    st.toast("Usage: /teach session <topic> (or /teach kg|due|path|review|stop)", false);
                } else {
                    st.teach_session = Some((topic.to_string(), 0));
                    st.teach_lens = "deep".into();
                    let kg_ctx = kg_probe_topic(&prom_core::default_knowledge_graph_db_path(), topic)
                        .ok()
                        .map(|rep| {
                            let held: Vec<String> = rep.held_propositions.iter().take(4).map(|p| p.statement.clone()).collect();
                            let prereqs: Vec<String> = rep.prerequisites.iter().map(|c| format!("{}({:.0}%)", c.slug, c.mastery * 100.0)).collect();
                            format!("\n[Knowledge Graph State] prereqs=[{}] held_propositions=[{}]", prereqs.join(", "), held.join("; "))
                        })
                        .unwrap_or_default();
                    st.toast(format!("Started LearnHarness Teach Session: {topic}"), true);
                    spawn_main_turn(
                        st,
                        client.clone(),
                        tx.clone(),
                        format!(
                            "Start a structured LearnHarness Measure -> Plan -> Teach session on `{topic}`:{kg_ctx}\n1. Probe my current baseline intuition and prerequisites.\n2. Ask one diagnostic question/prediction before explaining the full concept. Call `teach_kg` as understanding updates."
                        ),
                    );
                }
            } else if rest.is_empty() || matches!(low.as_str(), "off" | "brief" | "deep") {
                st.teach_lens = if rest.is_empty() {
                    if st.teach_lens == "off" { "brief".into() } else { "off".into() }
                } else {
                    low
                };
                st.toast(format!("Teach lens -> {}", st.teach_lens), false);
            } else {
                spawn_main_turn(st, client.clone(), tx.clone(), format!("Explain clearly how/why `{rest}` works in this codebase."));
            }
        }
        "/bench-harness" => {
            let msg = run_harness_benchmark(&st.cwd, rest.contains("--json"));
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/tutor" => {
            let out = run_tutor_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: out, thinking: String::new() });
            st.full_dirty = true;
        }
        "/consolidate" => {
            if rest.contains("--rollback") {
                let msg = match prom_core::rollback_lessons_to_anchor(&st.cwd) {
                    Ok(m) => m,
                    Err(e) => format!("consolidate rollback failed: {e}"),
                };
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            } else {
            let dry = rest.contains("--dry-run");
            let local_url = st.local_base_url.clone();
            let model = prom_core::route_request(prom_core::Lane::Coding, prom_core::Tier::Caveman, prom_core::OnlineMode::Offline, 0, 1, false).model.id;
            let cwd = st.cwd.clone();
            let cl = client.clone();
            let tx_c = tx.clone();
            st.toast(if dry { "Running consolidation dry-run..." } else { "Consolidating via local :8080..." }, false);
            tokio::spawn(async move {
                let mem_db = prom_core::default_memory_db_path();
                let traces_db = prom_core::default_traces_db_path();
                match cl.consolidate_local(&local_url, &model, &cwd, &mem_db, &traces_db, dry).await {
                    Ok(rep) => {
                        let _ = tx_c.send(UiMsg::CmdDone { label: "consolidate".into(), output: rep.format_summary(), ok: true });
                    }
                    Err(e) => {
                        let _ = tx_c.send(UiMsg::CmdDone { label: "consolidate".into(), output: format!("consolidate error: {e}"), ok: false });
                    }
                }
            });
            }
        }
        "/remember" => {
            let msg = run_remember_cmd(rest, &st.cwd, st.incognito);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/recall" => {
            let msg = run_recall_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/forget" => {
            let msg = run_forget_cmd(rest, st.incognito);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/note" => {
            let msg = run_note_cmd(rest, st.incognito);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/vault" => {
            let arg_owned = rest.to_string();
            let sub = arg_owned.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
            if matches!(sub.as_str(), "unlock" | "seal" | "sync") {
                let tx_v = tx.clone();
                st.toast(format!("Vault {sub} running..."), false);
                tokio::task::spawn_blocking(move || {
                    let out = run_vault_cmd(&arg_owned);
                    let ok = !out.starts_with("vault ") && !out.starts_with("Vault locked:") && !out.starts_with("No vault");
                    let _ = tx_v.send(UiMsg::CmdDone { label: format!("vault {sub}"), output: out, ok });
                });
            } else {
                let msg = run_vault_cmd(rest);
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            }
        }
        "/mcp" => {
            let trimmed_r = rest.trim().to_ascii_lowercase();
            if trimmed_r == "connect" || trimmed_r == "reload" || trimmed_r == "refresh" {
                if trimmed_r == "refresh" && let Some(reg_arc) = st.mcp.take() {
                    let cwd = st.cwd.clone();
                    let tx_m = tx.clone();
                    st.toast("Refreshing live MCP tool schemas...", false);
                    tokio::task::spawn_blocking(move || {
                        match Arc::try_unwrap(reg_arc) {
                            Ok(mut reg) => {
                                let notes = reg.refresh_all();
                                let _ = tx_m.send(UiMsg::McpConnected(Arc::new(reg), notes));
                            }
                            Err(_) => {
                                let (reg, notes) = McpRegistry::connect_all(&cwd);
                                let _ = tx_m.send(UiMsg::McpConnected(Arc::new(reg), notes));
                            }
                        }
                    });
                } else {
                    let cwd = st.cwd.clone();
                    let tx_m = tx.clone();
                    st.toast("Connecting stdio MCP servers...", false);
                    tokio::task::spawn_blocking(move || {
                        let (reg, notes) = McpRegistry::connect_all(&cwd);
                        let _ = tx_m.send(UiMsg::McpConnected(Arc::new(reg), notes));
                    });
                }
            } else {
                let mut msg = run_mcp_cmd(&st.cwd);
                if let Some(reg) = &st.mcp {
                    let fp = reg.schema_fingerprint();
                    msg.push_str(&format!("\nSchema fingerprint: {}", &fp[..fp.len().min(12)]));
                    let live = reg.summary();
                    if !live.is_empty() {
                        msg.push_str("\n\nLive connected MCP tools:\n  ");
                        msg.push_str(&live.join("\n  "));
                    }
                }
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            }
        }
        "/vpn" => {
            let msg = run_vpn_cmd(rest, &default_data_dir());
            st.vpn_mode = resolve_vpn_mode();
            st.main_ep = st.main_ep.clone().with_vpn(st.vpn_mode);
            st.worker_ep = st.worker_ep.clone().with_vpn(st.vpn_mode);
            st.persist_ui_settings();
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/stats" => {
            let mem_db = prom_core::default_memory_db_path();
            let notes_db = prom_core::default_notes_db_path();
            let kg_db = prom_core::default_knowledge_graph_db_path();
            let (tools, warns, mem_cnt) = prom_core::get_tool_analytics(&mem_db, 10);
            let notes_cnt = prom_core::notes_count(&notes_db);
            let kg_cnt = prom_core::kg_stats(&kg_db).map(|s| (s.concepts, s.due_now)).unwrap_or((0, 0));
            let mut out = format!(
                "Local Stats: {} memories | {} notes | {} KG concepts ({} due)\n",
                mem_cnt, notes_cnt, kg_cnt.0, kg_cnt.1
            );
            if tools.is_empty() {
                out.push_str("  Tool Patterns: none recorded yet.\n");
            } else {
                out.push_str("  Tool Patterns (ok / fail):\n");
                for t in tools {
                    let tot = t.ok_count + t.fail_count;
                    let rate = if tot > 0 { (t.ok_count as f64 * 100.0) / tot as f64 } else { 100.0 };
                    out.push_str(&format!("    - {:<12} ok={:<3} fail={:<3} ({:.0}% ok)\n", t.tool, t.ok_count, t.fail_count, rate));
                }
            }
            if !warns.is_empty() {
                out.push_str("  Top Failure Signatures:\n");
                for w in warns.iter().take(5) {
                    out.push_str(&format!("    - {} (x{}): {}\n", w.tool, w.count, w.signature));
                }
            }
            st.transcript.push(MainEntry { role: "sys", text: out.trim_end().into(), thinking: String::new() });
            st.full_dirty = true;
        }
        "/stone" | "/altar" => {
            let out = run_stone_cmd(rest);
            st.transcript.push(MainEntry { role: "sys", text: out, thinking: String::new() });
            st.full_dirty = true;
        }
        "/usage" => {
            if let Some(key) = st.api_key.clone() {
                let cl = client.clone();
                let tx_u = tx.clone();
                let vpn = st.vpn_mode;
                st.toast("Checking NanoGPT subscription usage...", false);
                tokio::spawn(async move {
                    match cl.fetch_subscription_usage(&key, vpn).await {
                        Ok(v) => { let _ = tx_u.send(UiMsg::CmdDone { label: "usage".into(), output: serde_json::to_string_pretty(&v).unwrap_or_default(), ok: true }); }
                        Err(e) => { let _ = tx_u.send(UiMsg::CmdDone { label: "usage".into(), output: e.to_string(), ok: false }); }
                    }
                });
            } else {
                st.toast("/usage requires NanoGPT API key.", false);
            }
        }
        "/server" => {
            let sub = rest.trim().to_ascii_lowercase();
            if sub == "stop" {
                if let Some(mut srv) = st.managed_server.take() {
                    let pid = srv.pid;
                    srv.stop();
                    st.toast(format!("Stopped managed llama-server PID {pid}."), false);
                } else {
                    st.toast("No managed llama-server child running (external :8080 left untouched).", false);
                }
            } else if sub.starts_with("start") {
                if st.managed_server.is_some() {
                    st.toast("Managed llama-server already running.", false);
                } else {
                    let inv = scan_local_models(&default_model_roots());
                    let route = route_request(st.lane, st.tier, OnlineMode::Offline, detect_vram_mb(), 4, false);
                    let gguf = inv.models.first().map(|m| PathBuf::from(&m.path));
                    let cache_dir = default_kv_cache_dir();
                    let (bin, args, envs) = build_llama_server_launch(&route, "127.0.0.1", 8080, gguf.as_deref(), cache_dir.as_deref(), None);
                    match ManagedLlamaServer::spawn(&bin, &args, &envs, &route.model.id, 8080) {
                        Ok(srv) => {
                            let pid = srv.pid;
                            st.managed_server = Some(srv);
                            st.toast(format!("Started managed llama-server PID {pid} ({}).", route.model.id), false);
                        }
                        Err(e) => st.toast(format!("server start error: {e}"), false),
                    }
                }
            } else if sub == "backends" {
                let cl = client.clone();
                let base = st.local_base_url.clone();
                let tx_s = tx.clone();
                tokio::spawn(async move {
                    let list = cl.probe_local_backends(&base).await;
                    let txt = list.iter().map(|b| format!("• {} ({}) online={} — {}", b.kind, b.url, b.online, b.detail)).collect::<Vec<_>>().join("\n");
                    let _ = tx_s.send(UiMsg::CmdDone { label: "server backends".into(), output: txt, ok: true });
                });
            } else {
                let cl = client.clone();
                let base = st.local_base_url.clone();
                let tx_s = tx.clone();
                let managed_pid = st.managed_server.as_ref().map(|s| s.pid);
                tokio::spawn(async move {
                    match cl.probe_server_props(&base).await {
                        Ok(props) => {
                            let out = format!("Local server ({base}, managed_pid={managed_pid:?}):\n  model={} | total_slots={} | n_ctx={}", props.model_alias, props.total_slots, props.n_ctx);
                            let _ = tx_s.send(UiMsg::CmdDone { label: "server".into(), output: out, ok: true });
                        }
                        Err(e) => {
                            let _ = tx_s.send(UiMsg::CmdDone { label: "server".into(), output: format!("offline ({e}) — run `/server start` or `/server backends`"), ok: false });
                        }
                    }
                });
            }
        }
        "/inventory" => {
            let msg = run_inventory_cmd(rest, st.incognito);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/heartbeat" => {
            let msg = run_heartbeat_cmd(rest, &st.cwd);
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/prefer" => {
            if rest.is_empty() {
                st.toast(format!("MoE offload prefer -> {}", st.prefer_moe.as_str()), false);
            } else {
                st.prefer_moe = MoEOffloadPrefer::parse(rest);
                st.persist_ui_settings();
                st.toast(format!("MoE offload prefer -> {}", st.prefer_moe.as_str()), false);
            }
        }
        "/diag" => {
            let cwd = st.cwd.clone();
            let mods = st.last_modified.clone();
            let incog = st.incognito;
            let tx_d = tx.clone();
            st.toast("Running workspace diagnostics...", false);
            tokio::task::spawn_blocking(move || {
                let diags = collect_workspace_diagnostics(&cwd, &mods);
                let tg = audit_test_weakening(&cwd, None);
                let passed = diags.is_empty() && !tg.weakened;
                let mut out = if diags.is_empty() {
                    "No compiler/lint diagnostics found.".to_string()
                } else {
                    diags.iter().map(|d| format!("[{}] {}:{} — {}", d.level, d.file, d.line, d.message)).collect::<Vec<_>>().join("\n")
                };
                if tg.weakened {
                    out.push_str(&format!("\n\n[TEST-GUARD] {}", tg.summary()));
                }
                if !incog {
                    prom_core::record_verdict(
                        &prom_core::default_verdicts_path(),
                        passed,
                        "diag",
                        if passed { "clean diag + test-guard" } else { &out },
                    );
                }
                let _ = tx_d.send(UiMsg::CmdDone { label: "diag".into(), output: out, ok: true });
            });
        }
        "/speak" => {
            let local_res = run_speak_cmd(rest);
            if local_res != "NO_LOCAL_TTS" {
                st.toast(local_res, false);
            } else if let Some(key) = st.api_key.clone() {
                let txt = rest.trim().to_string();
                let cl = client.clone();
                let tx_t = tx.clone();
                let vpn = st.vpn_mode;
                st.toast("Synthesizing cloud TTS (/audio/speech)...", false);
                tokio::spawn(async move {
                    let dst = PathBuf::from("/tmp/prom_tts.mp3");
                    match cl.cloud_tts(&txt, &dst, &key, vpn).await {
                        Ok(()) => {
                            let _ = std::process::Command::new("mpv").args(["--no-video", &dst.to_string_lossy()]).spawn();
                            let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: format!("Cloud TTS saved -> {}", dst.display()), ok: true });
                        }
                        Err(e) => { let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: format!("TTS error: {e}"), ok: false }); }
                    }
                });
            } else {
                st.toast("No local TTS (espeak-ng/spd-say) and no NanoGPT key for /audio/speech.", false);
            }
        }
        "/balance" => {
            if let Some(key) = st.api_key.clone() {
                let cl = client.clone();
                let tx_b = tx.clone();
                st.toast("Checking NanoGPT balance...", false);
                tokio::spawn(async move {
                    match cl.fetch_nanogpt_balance(&key).await {
                        Ok(v) => {
                            let bal = v.get("usd_balance").or_else(|| v.get("balance")).map(|x| x.to_string()).unwrap_or_else(|| v.to_string());
                            let _ = tx_b.send(UiMsg::BalanceFetched(Ok(format!("${}", bal.trim_matches('"')))));
                        }
                        Err(e) => { let _ = tx_b.send(UiMsg::BalanceFetched(Err(e.to_string()))); }
                    }
                });
            } else {
                st.toast("NanoGPT API key missing.", false);
            }
        }
        "/setup" => {
            st.api_key = prom_core::resolve_remote_api_key();
            st.models = load_ranked_remote_models(&default_remote_cache_path());
            st.macros = load_macros(&default_macros_dir());
            st.sessions = list_sessions(&default_sessions_dir(), true);
            st.refresh_palette();
            st.toast(format!("Reloaded env (key={}), {} models, {} macros.", if st.api_key.is_some() { "set" } else { "unset" }, st.models.len(), st.macros.len()), false);
        }
        "/3d" => match run_3d_cmd(rest, &st.cwd) {
            Ok((msg, maybe_glb)) => {
                if let Some(glb) = maybe_glb {
                    st.persisted_vars.insert("LAST_3D".into(), glb);
                }
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            }
            Err(e) => st.toast(format!("3d error: {e}"), false),
        },
        "/img" => {
            if rest.is_empty() {
                st.toast("Usage: /img [local:|rmbg:|layerize:|tile:|skybox:|sprite:|edit:]<prompt|path> [| out.png]", false);
            } else {
                let (spec_part, out_part) = match rest.split_once('|') {
                    Some((p, o)) if !p.trim().starts_with("edit:") => (p.trim().to_string(), o.trim().to_string()),
                    _ => (rest.to_string(), "/tmp/prom_img.png".to_string()),
                };
                let cl = client.clone();
                let tx_i = tx.clone();
                let key = st.api_key.clone();
                st.toast(format!("Image pipeline -> {out_part}..."), false);
                tokio::spawn(async move {
                    match cl.generate_or_transform_image(&spec_part, &PathBuf::from(&out_part), key.as_deref()).await {
                        Ok(model) => { let _ = tx_i.send(UiMsg::ImageGenerated { out_path: out_part, model, err: None }); }
                        Err(e) => { let _ = tx_i.send(UiMsg::ImageGenerated { out_path: out_part, model: String::new(), err: Some(e.to_string()) }); }
                    }
                });
            }
        }
        "/see" => {
            if rest.is_empty() {
                st.toast("Usage: /see [meta|zoom:<preset>|compare:<other.png>] <path.png|path.glb> [| question]", false);
            } else {
                let (lhs, q_str) = match rest.split_once('|') {
                    Some((p, q)) => (p.trim(), q.trim()),
                    None => (rest.trim(), "Describe and inspect this image/3D render cleanly."),
                };
                let toks: Vec<&str> = lhs.split_whitespace().collect();
                let mut mode_meta = false;
                let mut zoom_preset: Option<&str> = None;
                let mut compare_with: Option<&str> = None;
                let mut p_tok = "";
                for t in &toks {
                    if *t == "meta" {
                        mode_meta = true;
                    } else if let Some(z) = t.strip_prefix("zoom:") {
                        zoom_preset = Some(z);
                    } else if let Some(c) = t.strip_prefix("compare:") {
                        compare_with = Some(c);
                    } else {
                        p_tok = t;
                    }
                }
                let expand_var = |raw_t: &str| -> PathBuf {
                    let s = st.persisted_vars.get("LAST_3D").filter(|_| raw_t == "$LAST_3D").cloned()
                        .or_else(|| st.persisted_vars.get("LAST_IMG").filter(|_| raw_t == "$LAST_IMG").cloned())
                        .unwrap_or_else(|| raw_t.to_string());
                    if s.starts_with('/') { PathBuf::from(s) } else { st.cwd.join(s) }
                };
                let full_p = expand_var(p_tok);
                if mode_meta {
                    match std::fs::read(&full_p).and_then(|b| inspect_png_meta(&b).map_err(|e| std::io::Error::other(e.to_string()))) {
                        Ok(m) => {
                            st.transcript.push(MainEntry {
                                role: "sys",
                                text: format!("PNG meta `{}`: {}x{} | luma mean={:.1} std={:.1} | blank={}", full_p.display(), m.width, m.height, m.mean_luma, m.stddev_luma, m.is_likely_blank),
                                thinking: String::new(),
                            });
                            st.full_dirty = true;
                        }
                        Err(e) => st.toast(format!("see meta error: {e}"), false),
                    }
                } else if let Some(cmp_raw) = compare_with {
                    let full_b = expand_var(cmp_raw);
                    match (std::fs::read(&full_p), std::fs::read(&full_b)) {
                        (Ok(la), Ok(rb)) => match stitch_png_side_by_side(&la, &rb) {
                            Ok(stitched) => {
                                let out_cmp = PathBuf::from("/tmp/prom_compare.png");
                                let _ = std::fs::write(&out_cmp, &stitched);
                                st.msgs.push(ChatMessage::user_with_png_b64(q_str, &STANDARD.encode(&stitched)));
                                spawn_main_turn(st, client.clone(), tx.clone(), format!("Compare `{}` (left) vs `{}` (right): {q_str}", full_p.display(), full_b.display()));
                            }
                            Err(e) => st.toast(format!("compare stitch error: {e}"), false),
                        },
                        _ => st.toast("compare error reading one or both PNGs", false),
                    }
                } else if full_p.extension().and_then(|e| e.to_str()) == Some("glb") {
                    let preset = zoom_preset.unwrap_or("4panel");
                    let out_png = PathBuf::from("/tmp/prom_see_glb.png");
                    let render_res = parse_glb(&full_p).and_then(|doc| {
                        let mut r = HeadlessRenderer::new()?;
                        if preset == "4panel" {
                            r.render_world_4panel_png(&doc, &RenderOptions::default(), &out_png)
                        } else {
                            r.render_preset_png(&doc, &RenderOptions::default(), preset, &out_png)
                        }
                    });
                    match render_res.and_then(|_| Ok(std::fs::read(&out_png)?)) {
                        Ok(bytes) => {
                            st.msgs.push(ChatMessage::user_with_png_b64(q_str, &STANDARD.encode(&bytes)));
                            spawn_main_turn(st, client.clone(), tx.clone(), format!("Inspect 3D render (`{}` preset={preset}): {q_str}", full_p.display()));
                        }
                        Err(e) => st.toast(format!("see 3d error: {e}"), false),
                    }
                } else {
                    match std::fs::read(&full_p) {
                        Ok(bytes) => {
                            let b64 = STANDARD.encode(&bytes);
                            st.msgs.push(ChatMessage::user_with_png_b64(q_str, &b64));
                            spawn_main_turn(st, client.clone(), tx.clone(), format!("Inspect the attached image `{}`: {q_str}", full_p.display()));
                        }
                        Err(e) => st.toast(format!("see error: {e}"), false),
                    }
                }
            }
        }
        "/preview" => {
            let trimmed_p = rest.trim();
            if trimmed_p == "clear" {
                if st.kitty_inline_preview.take().is_some() {
                    let _ = write!(std::io::stdout(), "{}", delete_kitty_image(9001));
                    let _ = std::io::stdout().flush();
                }
                st.full_dirty = true;
            } else {
                let (kitty_mode, inline_mode, raw_target) = if let Some(r) = trimmed_p.strip_prefix("kitty") {
                    (true, false, r.trim())
                } else if let Some(r) = trimmed_p.strip_prefix("inline") {
                    (false, true, r.trim())
                } else {
                    (false, false, trimmed_p)
                };
                let target = if raw_target.is_empty() {
                    st.persisted_vars.get("LAST_3D").or_else(|| st.persisted_vars.get("LAST_IMG")).cloned().unwrap_or_default()
                } else {
                    raw_target.to_string()
                };
                if kitty_mode && !target.is_empty() && !target.ends_with(".glb") {
                    match std::fs::read(&target).and_then(|b| prom_render::png_dec::decode_png(&b).map_err(|e| std::io::Error::other(e.to_string()))) {
                        Ok(img) => {
                            let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
                            let (chunks, _) = img.rgba.as_chunks::<4>();
                            for px in chunks { rgb.extend_from_slice(&px[..3]); }
                            st.kitty_inline_preview = Some((target.clone(), img.width, img.height, rgb));
                            st.toast(format!("Kitty inline overlay: {target} (Esc /preview clear)"), true);
                            st.full_dirty = true;
                        }
                        Err(e) => st.toast(format!("kitty preview error: {e}"), false),
                    }
                } else if inline_mode && !target.is_empty() && !target.ends_with(".glb") {
                    match render_inline_png_summary(&PathBuf::from(&target)) {
                        Ok(ascii) => {
                            st.transcript.push(MainEntry { role: "sys", text: ascii, thinking: String::new() });
                            st.full_dirty = true;
                        }
                        Err(e) => st.toast(format!("inline preview error: {e}"), false),
                    }
                } else if target.ends_with(".glb") {
                    pop_viewer(st, &target, "default");
                } else if !target.is_empty() {
                    let _ = std::process::Command::new("xdg-open").arg(&target).spawn();
                    st.toast(format!("Previewing {target}"), false);
                } else {
                    st.toast("Usage: /preview [inline|kitty|clear] <path.png|path.glb>", false);
                }
            }
        }
        "/voice" => {
            let secs = rest.trim().parse::<u64>().unwrap_or(5);
            let tx_v = tx.clone();
            st.toast(format!("Recording {secs}s mic audio -> whisper-cli..."), true);
            tokio::spawn(async move {
                match record_and_transcribe_voice(secs).await {
                    Ok(txt) => { let _ = tx_v.send(UiMsg::VoiceTranscribed(Ok(txt))); }
                    Err(e) => { let _ = tx_v.send(UiMsg::VoiceTranscribed(Err(e.to_string()))); }
                }
            });
        }
        "/tab" => {
            st.tab = match rest.to_ascii_lowercase().as_str() {
                "1" | "workers" | "worker" => RightTab::Workers,
                "2" | "models" | "model" => RightTab::Models,
                "3" | "plan" => RightTab::Plan,
                "4" | "files" | "pins" => RightTab::Files,
                "5" | "macros" | "macro" => RightTab::Macros,
                "6" | "sessions" | "history" => RightTab::Sessions,
                "7" | "cua" | "osd" => RightTab::Cua,
                "8" | "events" | "log" => RightTab::Events,
                _ => st.tab.next(),
            };
            if st.layout == LayoutMode::Focus {
                st.layout = st.prev_layout;
            }
            st.full_dirty = true;
        }
        "/mode" => {
            let new_mode = OnlineMode::parse(rest);
            st.mode = new_mode;
            let ep = if new_mode == OnlineMode::Online {
                if let Some(best) = pick_best_remote_model(&st.models, st.lane, st.tier) {
                    LlmEndpoint::remote_model(best.id, st.api_key.clone())
                } else {
                    let route = route_request(st.lane, st.tier, new_mode, 16_304, 8, false);
                    LlmEndpoint::from_route(&route, st.api_key.clone())
                }
            } else {
                let route = route_request(st.lane, st.tier, OnlineMode::Offline, 16_304, 8, false);
                let mut ep = LlmEndpoint::from_route(&route, None);
                ep.base_url = st.local_base_url.clone();
                ep
            };
            st.main_ep = st.apply_ep_policies(ep);
            st.log_event(format!("mode -> {} ({})", new_mode.as_str(), short_model(&st.main_ep.model)));
            st.toast(format!("Mode -> {} | Main: {} [{}]", new_mode.as_str(), st.main_ep.model, st.main_ep.privacy_badge()), true);
            st.push_osd("Mode switched");
        }
        "/online" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts.first().map(|s| s.to_ascii_lowercase()).as_deref() {
                None | Some("") | Some("online") | Some("hybrid") | Some("offline") => {
                    let target = if rest.is_empty() { "online" } else { rest };
                    handle_command(st, client, tx, &format!("/mode {target}"));
                }
                Some("models") => {
                    let filt = parts[1..].join(" ");
                    handle_command(st, client, tx, &format!("/models {filt}"));
                }
                Some("model") => {
                    let spec = parts[1..].join(" ");
                    if spec.is_empty() {
                        st.tab = RightTab::Models;
                        st.full_dirty = true;
                    } else {
                        st.mode = OnlineMode::Online;
                        st.main_ep = st.resolve_endpoint_spec(&spec);
                        st.toast(format!("Online Main -> {} ({})", st.main_ep.model, st.price_for(&st.main_ep)), true);
                    }
                }
                Some("vpn") => {
                    let arg = parts[1..].join(" ");
                    handle_command(st, client, tx, &format!("/vpn {arg}"));
                }
                Some("rotate") => {
                    handle_command(st, client, tx, "/vpn rotate");
                }
                Some("lane") => {
                    if let Some(l) = parts.get(1) {
                        st.lane = Lane::parse(l);
                        if let Some(best) = pick_best_remote_model(&st.models, st.lane, st.tier) {
                            st.main_ep = st.apply_ep_policies(LlmEndpoint::remote_model(best.id, st.api_key.clone()));
                        }
                        st.toast(format!("Online lane -> {} | Main: {}", st.lane.as_str(), short_model(&st.main_ep.model)), false);
                    } else {
                        st.toast(format!("Active lane: {} (tee|uncensored|cheap|fast|best)", st.lane.as_str()), false);
                    }
                }
                Some("balance") => handle_command(st, client, tx, "/balance"),
                Some("setup") => handle_command(st, client, tx, "/sync"),
                _ => st.toast("Usage: /online [models|model <spec>|vpn <mode>|rotate|lane <lane>|balance|setup]", false),
            }
        }
        "/fast" | "/caveman" | "/best" | "/auto" => {
            let next_tier = match cmd {
                "/fast" => Tier::Xs,
                "/best" => Tier::Xl,
                _ => Tier::Caveman,
            };
            st.tier = next_tier;
            if st.mode == OnlineMode::Online {
                if let Some(best) = pick_best_remote_model(&st.models, st.lane, st.tier) {
                    st.main_ep = st.apply_ep_policies(LlmEndpoint::remote_model(best.id, st.api_key.clone()));
                }
            } else {
                let route = route_request(st.lane, st.tier, st.mode, 16_304, 8, false);
                st.main_ep = st.apply_ep_policies(LlmEndpoint::from_route(&route, st.api_key.clone()));
            }
            st.toast(format!("Tier -> {} | Main: {}", st.tier.as_str(), st.main_ep.model), false);
        }
        "/model" => {
            if rest.is_empty() {
                st.tab = RightTab::Models;
                st.full_dirty = true;
            } else {
                st.main_ep = st.resolve_endpoint_spec(rest);
                st.log_event(format!("main -> {}", short_model(&st.main_ep.model)));
                st.toast(format!("Main -> {} [{}] ({})", st.main_ep.model, st.main_ep.privacy_badge(), st.price_for(&st.main_ep)), true);
                st.push_osd("Main model changed");
            }
        }
        "/worker" => {
            if rest.is_empty() {
                st.tab = RightTab::Models;
                st.full_dirty = true;
            } else {
                st.worker_ep = st.resolve_endpoint_spec(rest);
                st.toast(format!("Worker -> {} [{}] ({})", st.worker_ep.model, st.worker_ep.privacy_badge(), st.price_for(&st.worker_ep)), false);
            }
        }
        "/ask" => {
            if rest.is_empty() {
                st.toast("Usage: /ask <prompt> or /ask <model|#rank> | <prompt>", false);
            } else if let Some((spec, p)) = rest.split_once('|') {
                let ep = st.resolve_endpoint_spec(spec);
                spawn_worker(st, client.clone(), tx.clone(), ep, p.trim().to_string());
            } else {
                let ep = st.worker_ep.clone();
                spawn_worker(st, client.clone(), tx.clone(), ep, rest.to_string());
            }
        }
        "/fanout" | "/swarm" => {
            if rest.is_empty() {
                st.toast("Usage: /fanout <prompt>", false);
            } else {
                spawn_main_turn(st, client.clone(), tx.clone(), rest.to_string());
                let cands: Vec<LlmEndpoint> = st
                    .models
                    .iter()
                    .filter(|m| m.is_tee && m.id != st.main_ep.model)
                    .take(2)
                    .map(|m| st.apply_ep_policies(LlmEndpoint::remote_model(m.id.clone(), st.api_key.clone())))
                    .collect();
                for ep in cands {
                    spawn_worker(st, client.clone(), tx.clone(), ep, rest.to_string());
                }
            }
        }
        "/swarm-wt" | "/race" => {
            let do_merge = rest.contains("--merge");
            let clean_rest = rest.replace("--merge", "").trim().to_string();
            let (n_soldiers, goal) = if let Some((n_s, g)) = clean_rest.split_once('|') {
                (n_s.trim().parse::<usize>().unwrap_or(2).clamp(1, 4), g.trim().to_string())
            } else {
                (2usize, clean_rest)
            };
            if goal.is_empty() {
                st.toast("Usage: /swarm-wt <N=2> [--merge] | <goal>", false);
            } else {
                let cwd = st.cwd.clone();
                let ep_base = st.worker_ep.clone();
                let cands: Vec<LlmEndpoint> = st
                    .models
                    .iter()
                    .filter(|m| m.is_tee)
                    .take(n_soldiers)
                    .map(|m| st.apply_ep_policies(LlmEndpoint::remote_model(m.id.clone(), st.api_key.clone())))
                    .collect();
                let endpoints: Vec<LlmEndpoint> = if cands.is_empty() { vec![ep_base; n_soldiers] } else { cands };
                let cl = client.clone();
                let tx_w = tx.clone();
                let pol = st.cua_policy;
                let inherited_kit = st.toolbox;
                let incog = st.incognito;
                st.tab = RightTab::Workers;
                st.toast(format!("Spawning {} git-worktree swarm soldiers...", endpoints.len()), true);
                tokio::spawn(async move {
                    let ts = unix_now_secs();
                    let mut handles = Vec::new();
                    for (idx, ep) in endpoints.into_iter().enumerate() {
                        let wt_dir = std::env::temp_dir().join(format!("prom_wt_{ts}_{idx}"));
                        let wt_branch = format!("prom-swarm-{ts}-{idx}");
                        let cwd_i = cwd.clone();
                        let goal_i = goal.clone();
                        let cl_i = cl.clone();
                        handles.push(tokio::spawn(async move {
                            let mk = std::process::Command::new("git")
                                .args(["worktree", "add", "-b", &wt_branch, &wt_dir.to_string_lossy(), "HEAD"])
                                .current_dir(&cwd_i)
                                .output();
                            let Ok(mk_o) = mk else {
                                return (0i32, PathBuf::new(), String::new(), format!("Soldier #{idx}: git worktree spawn error"));
                            };
                            if !mk_o.status.success() {
                                return (
                                    0,
                                    PathBuf::new(),
                                    String::new(),
                                    format!("Soldier #{idx}: git worktree add failed: {}", String::from_utf8_lossy(&mk_o.stderr).trim()),
                                );
                            }
                            let mut rt = AgentRuntime::new(pol);
                            rt.cwd = wt_dir.clone();
                            rt.toolbox = inherited_kit;
                            rt.max_ctx_chars = Some(48_000);
                            rt.autonomy = AutonomyMode::Unleashed;
                            let turn_res = rt.run_turn(&cl_i, &ep, &goal_i, 6).await;
                            let (ok_flag, summary, mods) = match turn_res {
                                Ok(t) if t.ok => (true, truncate_chars(&t.reply, 220), t.files_modified),
                                Ok(t) => (false, format!("cancelled/aborted: {}", truncate_chars(&t.reply, 180)), t.files_modified),
                                Err(e) => (false, format!("err: {e}"), Vec::new()),
                            };
                            let mut score = if ok_flag { 1 } else { 0 };
                            let verify = if let Some(test_cmd) = suggest_targeted_test_cmd(&wt_dir, &mods) {
                                match std::process::Command::new("sh").args(["-c", &test_cmd]).current_dir(&wt_dir).output() {
                                    Ok(o) if o.status.success() => { score += 5; format!("PASS ({test_cmd})") }
                                    Ok(o) => format!("FAIL ({}): {}", test_cmd, truncate_chars(String::from_utf8_lossy(&o.stderr).trim(), 90)),
                                    Err(e) => format!("ERR ({e})"),
                                }
                            } else {
                                "no test runner".into()
                            };
                            let tg = audit_test_weakening(&wt_dir, None);
                            let tg_note = if tg.weakened {
                                score -= 4;
                                format!(" | [TEST-GUARD] {}", tg.summary())
                            } else {
                                String::new()
                            };
                            if !incog {
                                prom_core::record_verdict(
                                    &prom_core::default_verdicts_path(),
                                    ok_flag && !tg.weakened && score >= 5,
                                    "swarm_wt",
                                    &verify,
                                );
                            }
                            let diff_stat = std::process::Command::new("git")
                                .args(["diff", "--stat"])
                                .current_dir(&wt_dir)
                                .output()
                                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                                .unwrap_or_default();
                            if !diff_stat.is_empty() { score += 2; }
                            (
                                score,
                                wt_dir.clone(),
                                wt_branch.clone(),
                                format!(
                                    "Soldier #{idx} [score={score} {}] worktree={} (branch={})\n  run={} | verify={verify}{tg_note}\n  diff={diff_stat}\n  note={summary}",
                                    short_model(&ep.model), wt_dir.display(), wt_branch, ok_flag
                                ),
                            )
                        }));
                    }
                    let mut results = Vec::new();
                    for h in handles {
                        if let Ok(r) = h.await { results.push(r); }
                    }
                    results.sort_by_key(|r| std::cmp::Reverse(r.0));
                    let mut merge_note = String::new();
                    if do_merge
                        && let Some((best_score, best_wt, _, _)) = results.first()
                        && *best_score > 0
                        && best_wt.is_dir()
                        && let Ok(diff_out) = std::process::Command::new("git").args(["diff"]).current_dir(best_wt).output()
                        && !diff_out.stdout.is_empty()
                    {
                        let patch_p = std::env::temp_dir().join(format!("prom_wt_win_{ts}.patch"));
                        let _ = std::fs::write(&patch_p, &diff_out.stdout);
                        let ap = std::process::Command::new("git").args(["apply", &patch_p.to_string_lossy()]).current_dir(&cwd).output();
                        merge_note = match ap {
                            Ok(o) if o.status.success() => format!("\n\n✓ Merged winning patch from {} into cwd!", best_wt.display()),
                            Ok(o) => format!("\n\n✗ Merge conflict applying {}: {}", patch_p.display(), String::from_utf8_lossy(&o.stderr).trim()),
                            Err(e) => format!("\n\n✗ Merge failed: {e}"),
                        };
                        let _ = std::fs::remove_file(&patch_p);
                    }
                    for (_, wt_d, wt_br, _) in &results {
                        if !wt_d.as_os_str().is_empty() {
                            let _ = std::process::Command::new("git").args(["worktree", "remove", "--force", &wt_d.to_string_lossy()]).current_dir(&cwd).output();
                        }
                        if !wt_br.is_empty() {
                            let _ = std::process::Command::new("git").args(["branch", "-D", wt_br]).current_dir(&cwd).output();
                        }
                    }
                    let mut out = results.into_iter().map(|x| x.3).collect::<Vec<_>>().join("\n\n");
                    out.push_str(&merge_note);
                    let _ = tx_w.send(UiMsg::CmdDone { label: "swarm-wt".into(), output: out, ok: true });
                });
            }
        }
        "/plan" => {
            st.tab = RightTab::Plan;
            if rest.eq_ignore_ascii_case("clear") {
                st.plan.clear();
                st.toast("Cleared plan.", false);
            } else if rest.eq_ignore_ascii_case("exec") {
                handle_command(st, client, tx, "/exec");
            } else if let Some(n_str) = rest.strip_prefix("rm ") {
                if let Ok(id) = n_str.trim().parse::<usize>() {
                    let before = st.plan.len();
                    st.plan.retain(|p| p.id != id);
                    for (idx, p) in st.plan.iter_mut().enumerate() {
                        p.id = idx + 1;
                    }
                    if st.plan.len() < before {
                        st.toast(format!("Removed plan step #{id}."), false);
                    } else {
                        st.toast(format!("Plan step #{id} not found."), false);
                    }
                } else {
                    st.toast("Usage: /plan rm <N>", false);
                }
            } else if let Some(n_str) = rest.strip_prefix("done ") {
                if let Ok(id) = n_str.trim().parse::<usize>()
                    && let Some(step) = st.plan.iter_mut().find(|p| p.id == id)
                {
                    step.status = PlanStatus::Done;
                    st.toast(format!("Marked step #{id} done."), false);
                }
            } else if !rest.is_empty() {
                let title = rest.strip_prefix("add ").unwrap_or(rest).trim().to_string();
                let id = st.plan.len() + 1;
                st.plan.push(PlanStep { id, title: title.clone(), status: PlanStatus::Pending, note: String::new() });
                st.log_event(format!("plan +{id}: {title}"));
                st.toast(format!("Added plan step #{id}."), false);
            }
            st.full_dirty = true;
        }
        "/do" => {
            if rest.is_empty() {
                st.toast("Usage: /do [--for 60s|2m] <goal>", false);
            } else if let Some(after_for) = rest.strip_prefix("--for ") {
                let mut sp = after_for.trim().splitn(2, ' ');
                let dur_tok = sp.next().unwrap_or("60s").trim().to_string();
                let goal = sp.next().unwrap_or("").trim().to_string();
                let secs = if let Some(m) = dur_tok.strip_suffix('m') {
                    m.parse::<u64>().unwrap_or(1) * 60
                } else {
                    dur_tok.trim_end_matches('s').parse::<u64>().unwrap_or(60)
                };
                if goal.is_empty() {
                    st.toast("Usage: /do --for 60s <goal>", false);
                } else {
                    let id = st.plan.len() + 1;
                    st.plan.push(PlanStep { id, title: format!("[{dur_tok}] {}", truncate_chars(&goal, 50)), status: PlanStatus::Running, note: String::new() });
                    st.tab = RightTab::Plan;
                    let cl = client.clone();
                    let ep = st.main_ep.clone();
                    let cwd = st.cwd.clone();
                    let pol = st.cua_policy;
                    let tx_d = tx.clone();
                    let plan_snap = st.plan.clone();
                    st.toast(format!("Running timed /do loop ({secs}s)..."), true);
                    tokio::spawn(async move {
                        let deadline = Instant::now() + Duration::from_secs(secs.clamp(10, 1800));
                        let mut round = 0usize;
                        let mut prompt = goal.clone();
                        let mut log = Vec::new();
                        let mut all_mods = Vec::new();
                        while Instant::now() < deadline && round < 4 {
                            round += 1;
                            let mut rt = AgentRuntime::new(pol);
                            rt.cwd = cwd.clone();
                            rt.autonomy = AutonomyMode::Unleashed;
                            match rt.run_turn(&cl, &ep, &prompt, 6).await {
                                Ok(t) => {
                                    all_mods.extend(t.files_modified.clone());
                                    let _ = write_state_md(&cwd, &goal, &format!("round-{round}"), &plan_snap, &all_mods);
                                    if let Some(test_cmd) = suggest_targeted_test_cmd(&cwd, &all_mods)
                                        && let Ok(out) = std::process::Command::new("sh").args(["-c", &test_cmd]).current_dir(&cwd).output()
                                    {
                                        if out.status.success() {
                                            log.push(format!("Round #{round}: verified PASS ({test_cmd})\n{}", truncate_chars(&t.reply, 200)));
                                            break;
                                        }
                                        let err = String::from_utf8_lossy(&out.stderr);
                                        log.push(format!("Round #{round}: tests failed, retrying"));
                                        prompt = format!("Fix failures from `{test_cmd}`:\n{}", truncate_chars(&err, 1200));
                                        continue;
                                    }
                                    log.push(format!("Round #{round}: {}", truncate_chars(&t.reply, 240)));
                                    break;
                                }
                                Err(e) => {
                                    log.push(format!("Round #{round} err: {e}"));
                                    break;
                                }
                            }
                        }
                        let _ = tx_d.send(UiMsg::CmdDone { label: format!("do --for {dur_tok}"), output: log.join("\n"), ok: true });
                    });
                }
            } else {
                let id = st.plan.len() + 1;
                st.plan.push(PlanStep { id, title: truncate_chars(rest, 60), status: PlanStatus::Running, note: String::new() });
                st.tab = RightTab::Plan;
                spawn_main_turn(st, client.clone(), tx.clone(), rest.to_string());
            }
        }
        "/exec" => {
            if let Some(pos) = st.plan.iter().position(|p| p.status == PlanStatus::Pending) {
                st.plan[pos].status = PlanStatus::Running;
                let prompt = format!("Execute plan step #{}: {}", st.plan[pos].id, st.plan[pos].title);
                spawn_main_turn(st, client.clone(), tx.clone(), prompt);
            } else {
                st.toast("No pending plan steps.", false);
            }
        }
        "/cwd" => {
            if rest.is_empty() {
                st.toast(format!("cwd: {}", st.cwd.display()), false);
            } else {
                let p = if rest.starts_with('/') { PathBuf::from(rest) } else { st.cwd.join(rest) };
                if p.is_dir() {
                    st.cwd = p.canonicalize().unwrap_or(p);
                    st.toast(format!("cwd -> {}", st.cwd.display()), false);
                } else {
                    st.toast(format!("not a directory: {}", p.display()), false);
                }
            }
        }
        "/diff" => spawn_shell(tx.clone(), st.cwd.clone(), "git status -s && git diff --stat".into()),
        "/bg" => {
            if rest.is_empty() {
                st.toast("Usage: /bg <shell cmd>", false);
            } else {
                st.log_event(format!("bg: {rest}"));
                let eff = if let Some((rt_bin, net_none)) = st.sandbox_mode.container_runtime()
                    && is_container_available(rt_bin)
                {
                    let argv = build_container_args(rt_bin, rest, &st.cwd, net_none);
                    argv.iter().map(|a| format!("'{}'", a.replace('\'', "'\\''"))).collect::<Vec<_>>().join(" ")
                } else if (st.sandbox_mode == SandboxMode::Bwrap || st.sandbox_bwrap) && is_bwrap_available() {
                    let argv = build_bwrap_args(&["sh", "-c", rest], &st.cwd, true);
                    argv.iter().map(|a| format!("'{}'", a.replace('\'', "'\\''"))).collect::<Vec<_>>().join(" ")
                } else {
                    rest.to_string()
                };
                spawn_shell(tx.clone(), st.cwd.clone(), eff);
            }
        }
        "/pin" => {
            st.tab = RightTab::Files;
            if rest.eq_ignore_ascii_case("clear") {
                st.pins.clear();
                st.toast("Cleared pinned files.", false);
            } else if let Some(rm) = rest.strip_prefix("rm ") {
                st.pins.retain(|p| p != rm.trim());
                st.toast(format!("Unpinned {}.", rm.trim()), false);
            } else if !rest.is_empty() && !rest.eq_ignore_ascii_case("ls") {
                let p = rest.trim().to_string();
                if !st.pins.contains(&p) {
                    st.pins.push(p.clone());
                }
                st.toast(format!("Pinned {p}."), false);
            }
            st.full_dirty = true;
        }
        "/unpin" => {
            if rest.is_empty() {
                st.toast("Usage: /unpin <path>", false);
            } else {
                handle_command(st, client, tx, &format!("/pin rm {}", rest.trim()));
            }
        }
        "/cat" => match read_file_slice(rest, &st.cwd, 12_000) {
            Ok((lbl, snip)) => {
                let raw_lines: Vec<String> = snip.lines().map(str::to_string).collect();
                st.viewer_file = Some((lbl.clone(), raw_lines));
                st.buf_cursor_active = true;
                st.buf_cur_line = 1;
                st.buf_cur_col = 0;
                st.sel_anchor = None;
                st.input_mode = InputMode::Normal;
                st.toast(format!("Viewing {lbl} (h/j/k/l/w/b move · v/V select · y yank · Enter attach · q close)"), false);
                st.full_dirty = true;
            }
            Err(e) => st.toast(format!("cat error: {e}"), false),
        },
        "/open" => {
            if !rest.is_empty() {
                let _ = std::process::Command::new("xdg-open")
                    .arg(rest)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn();
                st.toast(format!("Opened {rest}"), false);
            }
        }
        "/doctor" => {
            let caps = detect_capabilities();
            let vram = detect_vram_mb();
            let gpu_bk = detect_gpu_backend();
            let data_dir = prom_core::default_data_dir();
            let mem_cnt = prom_core::memory_count(&prom_core::default_memory_db_path());
            let note_cnt = prom_core::notes_count(&prom_core::default_notes_db_path());
            let vault_stat = prom_core::default_vault_status_summary(&data_dir);
            let stone_st = prom_core::stone_status(&prom_core::default_altar_path(), &prom_core::default_gain_path());
            let verd_st = prom_core::load_verdict_stats(&prom_core::default_verdicts_path());
            let msg = format!(
                "DOCTOR\n  GPU: {} ({} MiB VRAM) | Data: {}\n  NanoGPT key: {} | Cached models: {} | Sessions: {} | Macros: {}\n  Memory FTS5: {} | Notes FTS5: {} | Stone Altar: {}/{} ({:.0}%)\n  Token Gain: {} cmds (~{} toks saved) | Verdicts: {}/{} verified\n  {}\n  Sandbox: {} (bwrap={}, docker={}, podman={})\n  CUA: {:?} (capture={:?}, window={:?}, input={:?})\n  Layout: {} (split {}%) | keymap={}",
                gpu_bk.as_str(),
                vram,
                data_dir.display(),
                if st.api_key.is_some() { "set" } else { "missing" },
                st.models.len(),
                st.sessions.len(),
                st.macros.len(),
                mem_cnt,
                note_cnt,
                stone_st.altar_sacrificed,
                stone_st.altar_total,
                stone_st.altar_drain_pct(),
                stone_st.gain.commands,
                stone_st.gain.est_tokens_saved(),
                verd_st.verified,
                verd_st.total,
                vault_stat,
                st.sandbox_mode.as_str(),
                is_bwrap_available(),
                is_container_available("docker"),
                is_container_available("podman"),
                caps.session,
                caps.capture_tool,
                caps.window_tool,
                caps.input_tool,
                st.layout.as_str(),
                st.split_pct,
                if st.vim_enabled { "vim" } else { "standard" }
            );
            st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
            st.full_dirty = true;
        }
        "/settings" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let on_off = |s: &str| !matches!(s.to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no");
            match parts.first().map(|s| s.to_ascii_lowercase()).as_deref() {
                None | Some("show") => {
                    let cur = PromSettings {
                        layout: st.layout.as_str().into(),
                        split_pct: st.split_pct,
                        show_thoughts: st.show_thoughts,
                        verbose_tools: st.verbose_tools,
                        osd_enabled: st.osd_enabled,
                        sandbox_bwrap: st.sandbox_bwrap,
                        sandbox_mode: st.sandbox_mode,
                        auto_test: st.auto_test,
                        autonomy: st.autonomy,
                        reasoning: st.reasoning,
                        toolbox: st.toolbox,
                        prefer_moe: st.prefer_moe.as_str().into(),
                        vpn_mode: st.vpn_mode.as_str().into(),
                    };
                    st.transcript.push(MainEntry {
                        role: "sys",
                        text: format!(
                            "Active Settings (keymap={}, mode={}, path={}):\n{}",
                            if st.vim_enabled { "vim" } else { "standard" },
                            st.mode.as_str(),
                            prom_settings_path().display(),
                            serde_json::to_string_pretty(&cur).unwrap_or_default()
                        ),
                        thinking: String::new(),
                    });
                    st.full_dirty = true;
                }
                Some("save") => {
                    st.persist_ui_settings();
                    save_vim_preference(st.vim_enabled);
                    st.toast("Saved settings + keymap.", false);
                }
                Some("reset") => {
                    let def = PromSettings::default();
                    let _ = save_prom_settings(&def);
                    st.layout = LayoutMode::parse(&def.layout);
                    st.split_pct = def.split_pct;
                    st.show_thoughts = def.show_thoughts;
                    st.verbose_tools = def.verbose_tools;
                    st.osd_enabled = def.osd_enabled;
                    st.sandbox_bwrap = def.sandbox_bwrap;
                    st.auto_test = def.auto_test;
                    st.autonomy = def.autonomy;
                    st.reasoning = def.reasoning;
                    st.toolbox = def.toolbox;
                    st.toast("Reset settings to defaults.", false);
                    st.full_dirty = true;
                }
                Some(key) if parts.len() >= 2 => {
                    let val = parts[1];
                    match key.to_ascii_lowercase().as_str() {
                        "vim" | "keymap" => handle_command(st, client, tx, &format!("/vim {val}")),
                        "mode" => handle_command(st, client, tx, &format!("/mode {val}")),
                        "toolbox" => handle_command(st, client, tx, &format!("/toolbox {val}")),
                        "reasoning" => handle_command(st, client, tx, &format!("/reasoning {val}")),
                        "layout" => handle_command(st, client, tx, &format!("/layout {val}")),
                        "split" => handle_command(st, client, tx, &format!("/split {val}")),
                        "autonomy" => handle_command(st, client, tx, &format!("/autonomy {val}")),
                        "sandbox" => handle_command(st, client, tx, &format!("/sandbox {val}")),
                        "vpn" => handle_command(st, client, tx, &format!("/vpn {val}")),
                        "cua" => handle_command(st, client, tx, &format!("/cua {val}")),
                        "osd" => { st.osd_enabled = on_off(val); st.persist_ui_settings(); st.toast(format!("osd -> {}", st.osd_enabled), false); }
                        "thoughts" => { st.show_thoughts = on_off(val); st.persist_ui_settings(); st.full_dirty = true; }
                        "verbose" => { st.verbose_tools = on_off(val); st.persist_ui_settings(); st.full_dirty = true; }
                        "auto_test" | "auto-test" => { st.auto_test = on_off(val); st.persist_ui_settings(); st.toast(format!("auto_test -> {}", st.auto_test), false); }
                        other => st.toast(format!("Unknown setting '{other}'. Use /settings show|save|reset|<key> <val>."), false),
                    }
                }
                Some(key) => st.toast(format!("Usage: /settings {key} <value> (or /settings show|save|reset)"), false),
            }
        }
        "/models" => {
            st.tab = RightTab::Models;
            st.model_filter = if rest.eq_ignore_ascii_case("clear") { String::new() } else { rest.to_string() };
            st.model_cursor = 0;
            if st.layout == LayoutMode::Focus {
                st.layout = st.prev_layout;
            }
            st.full_dirty = true;
        }
        "/sync" => {
            let lane_filter = if rest.is_empty() { "tee" } else { rest }.to_string();
            let base = prom_core::resolve_remote_base_url();
            let key = st.api_key.clone();
            let cl = client.clone();
            let tx_sync = tx.clone();
            st.toast(format!("Syncing NanoGPT /models ({lane_filter})..."), false);
            tokio::spawn(async move {
                match cl.fetch_nanogpt_models(&base, key.as_deref(), &lane_filter, false, 40, true).await {
                    Ok(models) => { let _ = tx_sync.send(UiMsg::CatalogSynced { models, err: None }); }
                    Err(e) => { let _ = tx_sync.send(UiMsg::CatalogSynced { models: Vec::new(), err: Some(e.to_string()) }); }
                }
            });
        }
        "/macros" => {
            st.macros = load_macros(&default_macros_dir());
            st.refresh_palette();
            st.tab = RightTab::Macros;
            st.toast(format!("Loaded {} macros.", st.macros.len()), false);
        }
        "/macro" => {
            st.macros = load_macros(&default_macros_dir());
            if rest.is_empty() {
                st.tab = RightTab::Macros;
                st.full_dirty = true;
            } else {
                run_macro_by_name(st, client, tx, rest);
            }
        }
        "/view" => {
            let mut parts = rest.split_whitespace();
            if let Some(glb) = parts.next() {
                pop_viewer(st, glb, parts.next().unwrap_or("default"));
            } else {
                st.toast("Usage: /view <path.glb> [shader]", false);
            }
        }
        "/windows" => {
            st.tab = RightTab::Cua;
            match query_hyprland_windows() {
                Ok(v) => {
                    st.windows_snapshot = v.as_array().map(|arr| {
                        arr.iter().take(12).map(|w| {
                            format!("{}: {}", w.get("class").and_then(|x| x.as_str()).unwrap_or("?"), w.get("title").and_then(|x| x.as_str()).unwrap_or(""))
                        }).collect()
                    }).unwrap_or_default();
                    st.toast(format!("Found {} Hyprland windows.", st.windows_snapshot.len()), false);
                }
                Err(e) => st.toast(format!("windows error: {e}"), false),
            }
        }
        "/cua" => {
            st.cua_policy = if rest == "dry" || rest == "off" { CuaSafetyPolicy::DryRun } else { CuaSafetyPolicy::AllowInput };
            st.toast(format!("CUA policy -> {:?}", st.cua_policy), true);
            st.push_osd("CUA toggled");
        }
        "/osd" => {
            st.osd_enabled = if rest.eq_ignore_ascii_case("toggle") { !st.osd_enabled } else { rest != "off" && rest != "0" && rest != "false" };
            st.toast(format!("Desktop OSD -> {}", if st.osd_enabled { "ON" } else { "OFF" }), st.osd_enabled);
        }
        "/k" | "/palette" => {
            st.refresh_palette();
            st.palette_query = rest.to_string();
            st.palette_cursor = 0;
            st.input_mode = InputMode::Palette;
            st.full_dirty = true;
        }
        "/1" | "/2" | "/3" | "/4" => {
            let idx = cmd.as_bytes()[1].saturating_sub(b'1') as usize;
            let chips = contextual_action_chips(
                !st.last_modified.is_empty(),
                st.persisted_vars.contains_key("LAST_3D"),
                st.persisted_vars.contains_key("LAST_IMG"),
            );
            let target = chips[idx].cmd.clone();
            handle_command(st, client, tx, &target);
        }
        "/actions" => {
            let chips = contextual_action_chips(
                !st.last_modified.is_empty(),
                st.persisted_vars.contains_key("LAST_3D"),
                st.persisted_vars.contains_key("LAST_IMG"),
            );
            let txt = chips.iter().enumerate().map(|(i, c)| format!("/{}: {}", i + 1, c.label)).collect::<Vec<_>>().join(" | ");
            st.toast(format!("Chips (Alt+1..4 / SPC 1..4): {txt}"), false);
        }
        "/status" => {
            st.transcript.push(MainEntry {
                role: "sys",
                text: format!(
                    "Mode={} | Tier={} | Layout={} ({}%) | Main={} [{}] ({}) | Worker={} | CUA={:?} | OSD={} | vim={} | think={} | verb={} | vars={} | pins={} | plan={}",
                    st.mode.as_str(), st.tier.as_str(), st.layout.as_str(), st.split_pct,
                    st.main_ep.model, st.main_ep.privacy_badge(), st.price_for(&st.main_ep),
                    short_model(&st.worker_ep.model), st.cua_policy,
                    if st.osd_enabled { "on" } else { "off" },
                    if st.vim_enabled { "on" } else { "off" },
                    if st.show_thoughts { "on" } else { "off" },
                    if st.verbose_tools { "on" } else { "off" },
                    st.persisted_vars.len(), st.pins.len(), st.plan.len()
                ),
                thinking: String::new(),
            });
            st.full_dirty = true;
        }
        "/context" => {
            let sys_chars: usize = st.msgs.iter().filter(|m| m.role == "system")
                .filter_map(|m| m.content.as_ref().and_then(|v| v.as_str()))
                .map(str::len).sum();
            let turn_chars: usize = st.msgs.iter().filter(|m| m.role != "system")
                .filter_map(|m| m.content.as_ref().and_then(|v| v.as_str()))
                .map(str::len).sum();
            let pin_chars: usize = st.pins.iter().filter_map(|p| read_file_slice(p, &st.cwd, 2000).ok()).map(|(_, s)| s.len()).sum();
            let repomap_chars = build_pagerank_repomap(&st.cwd, 1800).len();
            let var_chars: usize = st.persisted_vars.iter().map(|(k, v)| k.len() + v.len()).sum();
            let total_tok = (sys_chars + turn_chars + pin_chars) / 4;
            let txt = format!(
                "Context Breakdown (~{total_tok} est tokens across {} msgs):\n  1. System/RepoMap : ~{} tok ({} chars)\n  2. Conversation   : ~{} tok ({} msgs)\n  3. Pinned files   : ~{} tok ({} pins)\n  4. State/$VARS    : ~{} tok ({} vars, {} plan steps)\n  5. Throughput/KV  : {:.1} t/s | TTFT {:.0}ms | kit={} | rsn={}",
                st.msgs.len(),
                sys_chars / 4,
                sys_chars,
                turn_chars / 4,
                st.msgs.len().saturating_sub(1),
                pin_chars / 4,
                st.pins.len(),
                (var_chars + repomap_chars) / 4,
                st.persisted_vars.len(),
                st.plan.len(),
                st.main_tok_s,
                st.main_ttft_ms,
                st.toolbox.as_str(),
                st.reasoning.as_str()
            );
            st.transcript.push(MainEntry { role: "sys", text: txt, thinking: String::new() });
            st.full_dirty = true;
        }
        "/focus-pane" => {
            st.pane_focus = if st.pane_focus == FocusPane::Left { FocusPane::Right } else { FocusPane::Left };
            st.toast(format!("Focus -> {}", if st.pane_focus == FocusPane::Left { "Main" } else { "Inspector" }), false);
            st.full_dirty = true;
        }
        "/var" => {
            if rest.eq_ignore_ascii_case("clear") {
                st.persisted_vars.clear();
                st.toast("Cleared $VARS.", false);
            } else if let Some((k, v)) = rest.split_once('=') {
                st.persisted_vars.insert(k.trim().into(), v.trim().into());
                st.toast(format!("Set ${}={}", k.trim(), v.trim()), false);
            } else {
                st.tab = RightTab::Files;
                st.full_dirty = true;
            }
        }
        "/history" => {
            st.sessions = list_sessions(&default_sessions_dir(), true);
            st.tab = RightTab::Sessions;
            st.full_dirty = true;
        }
        "/vim" | "/keymap" => {
            if rest.eq_ignore_ascii_case("off") || rest.eq_ignore_ascii_case("standard") {
                st.vim_enabled = false;
                st.input_mode = InputMode::Insert;
                save_vim_preference(false);
                st.toast("Keymap -> standard (saved).", false);
            } else {
                st.vim_enabled = true;
                save_vim_preference(true);
                st.toast("Keymap -> vim (saved; Esc Normal, <Space>/, leader).", false);
            }
        }
        "/keybind" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts.first().copied().unwrap_or("list") {
                "set" if parts.len() >= 4 => match st.keybinds.set_binding(parts[1], parts[2], &parts[3..].join(" ")) {
                    Ok(()) => st.toast(format!("Bound [{}] {}", parts[1], parts[2]), false),
                    Err(e) => st.toast(format!("keybind error: {e}"), false),
                },
                "reset" => {
                    let n = st.keybinds.reset(parts.get(1).copied(), parts.get(2).copied());
                    st.toast(format!("Reset {n} override(s)."), false);
                }
                _ => {
                    st.transcript.push(MainEntry { role: "sys", text: st.keybinds.summary_lines().join("\n"), thinking: String::new() });
                    st.full_dirty = true;
                }
            }
        }
        "/help" => {
            st.transcript.push(MainEntry {
                role: "sys",
                text: format_help_text(rest),
                thinking: String::new(),
            });
            st.full_dirty = true;
        }
        other => st.toast(format!("Unknown '{other}' (/help or Alt+P palette)."), false),
    }
}

fn save_vim_preference(vim: bool) {
    let p = default_data_dir().join("settings.json");
    if let Some(par) = p.parent() {
        let _ = std::fs::create_dir_all(par);
    }
    let mut val = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("keymap".into(), serde_json::Value::String(if vim { "vim" } else { "standard" }.into()));
    }
    if let Ok(pretty) = serde_json::to_string_pretty(&val) {
        let _ = std::fs::write(p, format!("{pretty}\n"));
    }
}

fn vim_char_class(c: char) -> u8 {
    if c.is_whitespace() {
        0
    } else if c.is_alphanumeric() || c == '_' {
        1
    } else {
        2
    }
}

fn buf_char_at(lines: &[String], l: usize, c: usize) -> Option<char> {
    lines.get(l).and_then(|s| s.chars().nth(c))
}

fn step_buf_backward(lines: &[String], l: &mut usize, c: &mut usize) -> bool {
    if *c > 0 {
        *c -= 1;
        return true;
    }
    while *l > 0 {
        *l -= 1;
        let len = lines[*l].chars().count();
        if len > 0 {
            *c = len - 1;
            return true;
        }
    }
    false
}

fn step_buf_forward(lines: &[String], l: &mut usize, c: &mut usize) -> bool {
    let len = lines.get(*l).map(|s| s.chars().count()).unwrap_or(0);
    if *c + 1 < len {
        *c += 1;
        return true;
    }
    while *l + 1 < lines.len() {
        *l += 1;
        *c = 0;
        if !lines[*l].is_empty() {
            return true;
        }
    }
    false
}

/// Cross-line Vim word motions (`w`/`W`/`b`/`B`/`e`/`E`/`ge`) over rendered lines.
fn move_buf_word(
    lines: &[String],
    line: &mut usize,
    col: &mut usize,
    forward: bool,
    big_word: bool,
    to_end: bool,
) {
    if lines.is_empty() {
        return;
    }
    let mut l = (*line).min(lines.len() - 1);
    let len0 = lines[l].chars().count();
    let mut c = (*col).min(len0.saturating_sub(1));

    if forward && !to_end {
        if let Some(ch) = buf_char_at(lines, l, c)
            && !ch.is_whitespace()
        {
            let cls = if big_word { 1 } else { vim_char_class(ch) };
            while let Some(nx) = buf_char_at(lines, l, c) {
                let same = if big_word { !nx.is_whitespace() } else { vim_char_class(nx) == cls };
                if !same {
                    break;
                }
                if c + 1 < lines[l].chars().count() {
                    c += 1;
                } else if l + 1 < lines.len() {
                    l += 1;
                    c = 0;
                    break;
                } else {
                    c = lines[l].chars().count().saturating_sub(1);
                    *line = l;
                    *col = c;
                    return;
                }
            }
        }
        loop {
            let cur_len = lines[l].chars().count();
            if cur_len == 0 {
                if l + 1 < lines.len() { l += 1; c = 0; continue; }
                break;
            }
            if c >= cur_len {
                if l + 1 < lines.len() { l += 1; c = 0; continue; }
                c = cur_len.saturating_sub(1);
                break;
            }
            if let Some(ch) = buf_char_at(lines, l, c)
                && ch.is_whitespace()
            {
                if c + 1 < cur_len { c += 1; } else if l + 1 < lines.len() { l += 1; c = 0; } else { break; }
            } else {
                break;
            }
        }
    } else if forward && to_end {
        if !step_buf_forward(lines, &mut l, &mut c) {
            return;
        }
        while buf_char_at(lines, l, c).map(char::is_whitespace).unwrap_or(false) {
            if !step_buf_forward(lines, &mut l, &mut c) {
                break;
            }
        }
        if let Some(ch) = buf_char_at(lines, l, c) {
            let cls = if big_word { 1 } else { vim_char_class(ch) };
            let cur_len = lines[l].chars().count();
            while c + 1 < cur_len {
                if let Some(nx) = buf_char_at(lines, l, c + 1)
                    && (if big_word { !nx.is_whitespace() } else { vim_char_class(nx) == cls })
                {
                    c += 1;
                } else {
                    break;
                }
            }
        }
    } else if !forward && !to_end {
        if !step_buf_backward(lines, &mut l, &mut c) {
            return;
        }
        while buf_char_at(lines, l, c).map(char::is_whitespace).unwrap_or(false) {
            if !step_buf_backward(lines, &mut l, &mut c) {
                break;
            }
        }
        if let Some(ch) = buf_char_at(lines, l, c) {
            let cls = if big_word { 1 } else { vim_char_class(ch) };
            while c > 0 {
                if let Some(pv) = buf_char_at(lines, l, c - 1)
                    && (if big_word { !pv.is_whitespace() } else { vim_char_class(pv) == cls })
                {
                    c -= 1;
                } else {
                    break;
                }
            }
        }
    } else {
        // `ge`: backward to end of previous word
        if !step_buf_backward(lines, &mut l, &mut c) {
            return;
        }
        while buf_char_at(lines, l, c).map(char::is_whitespace).unwrap_or(false) {
            if !step_buf_backward(lines, &mut l, &mut c) {
                break;
            }
        }
    }
    *line = l;
    *col = c.min(lines[l].chars().count().saturating_sub(1));
}

fn find_char_in_line(line: &str, col: usize, mode: char, target: char) -> Option<usize> {
    let cs: Vec<char> = line.chars().collect();
    if cs.is_empty() {
        return None;
    }
    match mode {
        'f' | 't' => cs
            .iter()
            .enumerate()
            .skip(col + 1)
            .find_map(|(idx, &c)| (c == target).then(|| if mode == 't' { idx.saturating_sub(1) } else { idx })),
        'F' | 'T' => cs
            .iter()
            .enumerate()
            .take(col.min(cs.len()))
            .rev()
            .find_map(|(idx, &c)| (c == target).then(|| if mode == 'T' { (idx + 1).min(cs.len() - 1) } else { idx })),
        _ => None,
    }
}

fn match_bracket_in_line(line: &str, col: usize) -> Option<usize> {
    let cs: Vec<char> = line.chars().collect();
    let pairs = [('(', ')'), ('[', ']'), ('{', '}'), ('<', '>')];
    let mut start = col.min(cs.len().saturating_sub(1));
    let find_pair = |ch: char| -> Option<(char, char, isize)> {
        for &(o, cl) in &pairs {
            if ch == o { return Some((o, cl, 1)); }
            if ch == cl { return Some((cl, o, -1)); }
        }
        None
    };
    let mut spec = cs.get(start).copied().and_then(find_pair);
    if spec.is_none()
        && let Some((idx, s)) = cs.iter().enumerate().skip(start).find_map(|(i, &ch)| find_pair(ch).map(|s| (i, s)))
    {
        start = idx;
        spec = Some(s);
    }
    let (open_ch, close_ch, dir) = spec?;
    let mut depth = 0isize;
    let mut i = start as isize;
    while i >= 0 && (i as usize) < cs.len() {
        let ch = cs[i as usize];
        if ch == open_ch { depth += 1; } else if ch == close_ch { depth -= 1; }
        if depth == 0 {
            return Some(i as usize);
        }
        i += dir;
    }
    None
}

fn key_to_token(key: &Key) -> String {
    match key {
        Key::Char(' ') => "<Space>".into(),
        Key::Char(c) => c.to_string(),
        Key::Esc => "<Esc>".into(),
        Key::Enter => "<CR>".into(),
        Key::AltEnter => "<M-CR>".into(),
        Key::Tab => "<Tab>".into(),
        Key::BackTab => "<S-Tab>".into(),
        Key::Backspace => "<BS>".into(),
        Key::Delete => "<Del>".into(),
        Key::Up => "<Up>".into(),
        Key::Down => "<Down>".into(),
        Key::Left => "<Left>".into(),
        Key::Right => "<Right>".into(),
        Key::Home => "<Home>".into(),
        Key::End => "<End>".into(),
        Key::PageUp => "<PgUp>".into(),
        Key::PageDown => "<PgDn>".into(),
        Key::CtrlA => "<C-a>".into(),
        Key::CtrlB => "<C-b>".into(),
        Key::CtrlC => "<C-c>".into(),
        Key::CtrlD => "<C-d>".into(),
        Key::CtrlE => "<C-e>".into(),
        Key::CtrlF => "<C-f>".into(),
        Key::CtrlG => "<C-g>".into(),
        Key::CtrlK => "<C-k>".into(),
        Key::CtrlL => "<C-l>".into(),
        Key::CtrlN => "<C-n>".into(),
        Key::CtrlP => "<C-p>".into(),
        Key::CtrlR => "<C-r>".into(),
        Key::CtrlU => "<C-u>".into(),
        Key::CtrlW => "<C-w>".into(),
        Key::CtrlY => "<C-y>".into(),
        Key::CtrlZ => "<C-z>".into(),
        Key::Alt(c) => format!("<M-{c}>"),
        Key::F(n) => format!("<F{n}>"),
        _ => String::new(),
    }
}

fn right_tab_list_len(st: &AppState) -> usize {
    match st.tab {
        RightTab::Workers => st.workers.len().min(6),
        RightTab::Models => st.filtered_models().len(),
        RightTab::Plan => st.plan.len(),
        RightTab::Files => st.pins.len(),
        RightTab::Macros => st.macros.len(),
        RightTab::Sessions => st.sessions.len(),
        RightTab::Cua => st.windows_snapshot.len().min(5),
        RightTab::Events => st.events.len(),
    }
}

fn active_tab_cursor_mut(st: &mut AppState) -> &mut usize {
    match st.tab {
        RightTab::Workers => &mut st.workers_cursor,
        RightTab::Models => &mut st.model_cursor,
        RightTab::Plan => &mut st.plan_cursor,
        RightTab::Files => &mut st.files_cursor,
        RightTab::Macros => &mut st.macros_cursor,
        RightTab::Sessions => &mut st.sessions_cursor,
        RightTab::Cua => &mut st.cua_cursor,
        RightTab::Events => &mut st.events_cursor,
    }
}

fn execute_right_tab_action(
    st: &mut AppState,
    client: &LlmClient,
    tx: &mpsc::UnboundedSender<UiMsg>,
    key: &Key,
) {
    let cur = *active_tab_cursor_mut(st);
    match st.tab {
        RightTab::Workers => {
            if *key == Key::Enter
                && let Some(w) = st.workers.get(cur)
            {
                st.transcript.push(MainEntry {
                    role: "sys",
                    text: format!("Worker #{} ({}):\n{}", w.id, short_model(&w.model), w.output),
                    thinking: String::new(),
                });
                st.pane_focus = FocusPane::Left;
                st.full_dirty = true;
            }
        }
        RightTab::Models => {
            if let Some((_, m)) = st.filtered_models().get(cur).map(|(ri, m)| (*ri, (*m).clone())) {
                if *key == Key::Char('w') {
                    st.worker_ep = LlmEndpoint::remote_model(m.id.clone(), st.api_key.clone());
                    st.toast(format!("Worker -> {} ({})", short_model(&m.id), m.price_label()), false);
                } else if *key == Key::Enter {
                    st.main_ep = LlmEndpoint::remote_model(m.id.clone(), st.api_key.clone());
                    st.toast(format!("Main -> {} ({})", short_model(&m.id), m.price_label()), true);
                }
                st.full_dirty = true;
            }
        }
        RightTab::Plan => {
            if *key == Key::Enter {
                if let Some(step) = st.plan.get(cur).cloned() {
                    handle_command(st, client, tx, &format!("/do {}", step.title));
                }
            } else if *key == Key::Char(' ') {
                if let Some(step) = st.plan.get_mut(cur) {
                    step.status = if step.status == PlanStatus::Done { PlanStatus::Pending } else { PlanStatus::Done };
                    st.full_dirty = true;
                }
            } else if *key == Key::Char('d') && cur < st.plan.len() {
                st.plan.remove(cur);
                st.plan_cursor = cur.min(st.plan.len().saturating_sub(1));
                st.full_dirty = true;
            }
        }
        RightTab::Files => {
            if let Some(pin) = st.pins.get(cur).cloned() {
                if *key == Key::Char('d') {
                    st.pins.remove(cur);
                    st.files_cursor = cur.min(st.pins.len().saturating_sub(1));
                    st.toast(format!("Unpinned {pin}"), false);
                } else if *key == Key::Enter {
                    handle_command(st, client, tx, &format!("/cat {pin}"));
                    st.pane_focus = FocusPane::Left;
                }
                st.full_dirty = true;
            }
        }
        RightTab::Macros => {
            if *key == Key::Enter
                && let Some(m) = st.macros.get(cur).map(|x| x.name.clone())
            {
                run_macro_by_name(st, client, tx, &m);
            }
        }
        RightTab::Sessions => {
            if *key == Key::Enter
                && let Some(sess) = st.sessions.get(cur).cloned()
            {
                let id = sess.id;
                handle_command(st, client, tx, &format!("/resume {id}"));
                st.pane_focus = FocusPane::Left;
            }
        }
        RightTab::Cua => {
            if *key == Key::Enter
                && let Some(w) = st.windows_snapshot.get(cur)
            {
                st.toast(format!("Window: {w}"), false);
            }
        }
        RightTab::Events => {
            if *key == Key::Enter
                && let Some(ev) = st.events.iter().rev().nth(cur).cloned()
            {
                st.transcript.push(MainEntry { role: "sys", text: format!("Event: {ev}"), thinking: String::new() });
                st.full_dirty = true;
            }
        }
    }
}

fn execute_keybind_target(
    st: &mut AppState,
    client: &LlmClient,
    tx: &mpsc::UnboundedSender<UiMsg>,
    target: &str,
    buf_len: usize,
) -> bool {
    if target == "nop" {
        return true;
    }
    if target.starts_with('/') {
        handle_command(st, client, tx, target);
        return true;
    }
    match target {
        "open_palette" => {
            st.refresh_palette();
            st.palette_query.clear();
            st.palette_cursor = 0;
            st.input_mode = InputMode::Palette;
            st.full_dirty = true;
        }
        "open_ex" => { st.ex_buf.clear(); st.ex_cursor = 0; st.input_mode = InputMode::Command; st.full_dirty = true; }
        "find_fwd" => { st.find_buf.clear(); st.input_mode = InputMode::Find { backward: false }; st.full_dirty = true; }
        "find_bwd" => { st.find_buf.clear(); st.input_mode = InputMode::Find { backward: true }; st.full_dirty = true; }
        "find_next" if !st.find_query.is_empty() => { let (q, b) = (st.find_query.clone(), st.find_backward); st.jump_find(&q, b); }
        "find_prev" if !st.find_query.is_empty() => { let (q, b) = (st.find_query.clone(), !st.find_backward); st.jump_find(&q, b); }
        "scroll_up" => { st.main_scroll = st.main_scroll.saturating_add(4); st.full_dirty = true; }
        "scroll_down" => { st.main_scroll = st.main_scroll.saturating_sub(4); st.full_dirty = true; }
        "scroll_half_up" => { st.buf_cursor_active = true; st.buf_cur_line = st.buf_cur_line.saturating_sub(10); st.full_dirty = true; }
        "scroll_half_down" => { st.buf_cursor_active = true; st.buf_cur_line = (st.buf_cur_line + 10).min(buf_len.saturating_sub(1)); st.full_dirty = true; }
        "scroll_top" => { st.buf_cursor_active = true; st.buf_cur_line = 0; st.buf_cur_col = 0; st.full_dirty = true; }
        "scroll_bot" => { st.buf_cursor_active = true; st.buf_cur_line = buf_len.saturating_sub(1); st.buf_cur_col = 0; st.main_scroll = 0; st.full_dirty = true; }
        "cursor_up" => { st.buf_cursor_active = true; st.buf_cur_line = st.buf_cur_line.saturating_sub(1); st.full_dirty = true; }
        "cursor_down" => { st.buf_cursor_active = true; st.buf_cur_line = (st.buf_cur_line + 1).min(buf_len.saturating_sub(1)); st.full_dirty = true; }
        "cursor_left" => { st.cursor_char = st.cursor_char.saturating_sub(1); st.input_dirty = true; }
        "cursor_right" => { st.cursor_char = (st.cursor_char + 1).min(st.input.chars().count()); st.input_dirty = true; }
        "cursor_word_next" => st.move_input_word_right(false),
        "cursor_word_back" => st.move_input_word_left(false),
        "cursor_word_end" => st.move_input_word_end(false),
        "visual_char" => {
            st.buf_cursor_active = true;
            st.sel_anchor = Some((st.buf_cur_line, st.buf_cur_col));
            st.input_mode = InputMode::Visual { linewise: false };
            st.full_dirty = true;
        }
        "visual_line" => {
            st.buf_cursor_active = true;
            st.sel_anchor = Some((st.buf_cur_line, st.buf_cur_col));
            st.input_mode = InputMode::Visual { linewise: true };
            st.full_dirty = true;
        }
        "enter_insert" => { st.buf_cursor_active = false; st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "enter_append" => { st.buf_cursor_active = false; st.cursor_char = (st.cursor_char + 1).min(st.input.chars().count()); st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "enter_insert_bol" => { st.buf_cursor_active = false; st.cursor_char = st.current_input_line_bounds().0; st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "enter_append_eol" => { st.buf_cursor_active = false; st.cursor_char = st.current_input_line_bounds().1; st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "open_below" => { st.buf_cursor_active = false; st.insert_char('\n'); st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "undo" => st.undo_input(),
        "redo" => st.redo_input(),
        "delete_line" | "clear_buf" => { st.push_undo(); st.kill_ring = st.input.clone(); st.set_input(String::new()); st.full_dirty = true; }
        "change_line" => { st.push_undo(); st.kill_ring = st.input.clone(); st.set_input(String::new()); st.input_mode = InputMode::Insert; st.full_dirty = true; }
        "next_tab" => { st.tab = st.tab.next(); st.full_dirty = true; }
        "prev_tab" => { st.tab = st.tab.prev(); st.full_dirty = true; }
        "focus_pane" => { st.pane_focus = if st.pane_focus == FocusPane::Left { FocusPane::Right } else { FocusPane::Left }; st.full_dirty = true; }
        "yank" => {
            if let Some(last) = st.transcript.iter().rev().find(|e| e.role == "assistant" && !e.text.trim().is_empty()) {
                let txt = last.text.clone();
                let mut out_io = std::io::stdout();
                copy_to_clipboard(&txt, &mut out_io);
                st.kill_ring = txt;
                st.toast("Yanked to clipboard + /tmp/prom_yank.txt", false);
            }
        }
        "yank_attach" => {
            if let Some(last) = st.transcript.iter().rev().find(|e| e.role == "assistant" && !e.text.trim().is_empty()) {
                let txt = last.text.clone();
                st.insert_str_at_cursor(&format!("Regarding `{}`: ", truncate_chars(&txt.replace('\n', " "), 140)));
                st.input_mode = InputMode::Insert;
                st.full_dirty = true;
            }
        }
        "quit" => { st.quit = true; }
        "cancel" => { st.input_mode = InputMode::Normal; st.full_dirty = true; }
        _ => return false,
    }
    true
}

fn format_osc52_sequence(txt: &str, in_tmux: bool) -> String {
    let b64 = STANDARD.encode(txt.as_bytes());
    if in_tmux {
        format!("\x1bPtmux;\x1b\x1b]52;c;{b64}\x07\x1b\\")
    } else {
        format!("\x1b]52;c;{b64}\x07")
    }
}

fn copy_to_clipboard(txt: &str, out_io: &mut std::io::Stdout) {
    let _ = prom_core::atomic_write_bytes(std::path::Path::new("/tmp/prom_yank.txt"), txt.as_bytes());
    let text_owned = txt.to_string();
    std::thread::spawn(move || {
        let candidates: &[(&str, &[&str])] = &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ];
        for (bin, args) in candidates {
            if let Ok(mut ch) = std::process::Command::new(bin)
                .args(*args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let Some(mut si) = ch.stdin.take() {
                    let _ = si.write_all(text_owned.as_bytes());
                }
                let _ = ch.wait();
                break;
            }
        }
    });
    let osc = format_osc52_sequence(txt, std::env::var_os("TMUX").is_some());
    let _ = out_io.write_all(osc.as_bytes());
    let _ = out_io.flush();
}

fn extract_visual_selection(
    buf_lines: &[String],
    sel_anchor: Option<(usize, usize)>,
    b_line: usize,
    b_col: usize,
    mode: InputMode,
) -> (String, usize, usize) {
    if let Some((al, ac)) = sel_anchor {
        let ((sl, sc), (el, ec)) = if (al, ac) <= (b_line, b_col) {
            ((al, ac), (b_line, b_col))
        } else {
            ((b_line, b_col), (al, ac))
        };
        let linewise = matches!(mode, InputMode::Visual { linewise: true });
        let end_clamped = el.min(buf_lines.len().saturating_sub(1));
        let mut chunks = Vec::new();
        for (li, ltxt) in buf_lines.iter().enumerate().take(end_clamped + 1).skip(sl) {
            if linewise {
                chunks.push(ltxt.clone());
            } else {
                let cs: Vec<char> = ltxt.chars().collect();
                let c0 = if li == sl { sc.min(cs.len()) } else { 0 };
                let c1 = if li == el { (ec + 1).min(cs.len()) } else { cs.len() };
                chunks.push(cs[c0..c1].iter().collect());
            }
        }
        (chunks.join("\n"), sl + 1, el + 1)
    } else {
        (buf_lines.get(b_line).cloned().unwrap_or_default(), b_line + 1, b_line + 1)
    }
}

pub async fn run_live_tui(cfg: LiveTuiConfig, client: LlmClient) -> Result<()> {
    let _fg_lock = FgLockGuard::enter("prom live");
    let mut st = AppState::new(cfg);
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
