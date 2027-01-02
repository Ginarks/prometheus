//! Live TUI slash-command dispatch, worker/main task spawning, macros & Tab completion menu.

use std::path::Path;

use crate::live_cmds::{format_bench_models_report, parse_and_save_external_baseline};

use super::*;

pub(super) fn spawn_main_turn(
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

pub(super) fn spawn_worker(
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

pub(super) fn spawn_shell(tx: mpsc::UnboundedSender<UiMsg>, cwd: PathBuf, cmd: String) {
    let label = cmd.clone();
    tokio::spawn(async move {
        let mut command = tokio::process::Command::new("sh");
        command.args(["-c", &cmd]).current_dir(cwd);
        for k in prom_core::SECRET_ENV_KEYS {
            command.env_remove(k);
        }
        command.stdin(std::process::Stdio::null());
        command.stdout(std::process::Stdio::piped());
        command.stderr(std::process::Stdio::piped());
        #[cfg(unix)]
        command.process_group(0);

        let Ok(child) = command.spawn() else {
            let _ = tx.send(UiMsg::CmdDone { label, output: "failed to spawn shell command".into(), ok: false });
            return;
        };
        #[cfg(unix)]
        let pgid = child.id();
        let wait_fut = child.wait_with_output();
        match tokio::time::timeout(Duration::from_secs(60), wait_fut).await {
            Ok(Ok(o)) => {
                let mut text = String::from_utf8_lossy(&o.stdout).to_string();
                let err = String::from_utf8_lossy(&o.stderr);
                if !err.trim().is_empty() {
                    text.push_str(&err);
                }
                let scrubbed = prom_agent::scrub_sensitive_text(text.trim());
                let compressed = prom_agent::compress_cli_output(&scrubbed, 900);
                let _ = tx.send(UiMsg::CmdDone {
                    label,
                    output: compressed,
                    ok: o.status.success(),
                });
            }
            Ok(Err(e)) => {
                let _ = tx.send(UiMsg::CmdDone { label, output: e.to_string(), ok: false });
            }
            Err(_) => {
                #[cfg(unix)]
                if let Some(id) = pgid {
                    let _ = std::process::Command::new("kill")
                        .args(["-KILL", &format!("-{id}")])
                        .status();
                }
                let _ = tx.send(UiMsg::CmdDone {
                    label,
                    output: "shell command timed out after 60s".into(),
                    ok: false,
                });
            }
        }
    });
}

pub(super) fn run_macro_by_name(st: &mut AppState, client: &LlmClient, tx: &mpsc::UnboundedSender<UiMsg>, name: &str) {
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

pub(super) fn pop_viewer(st: &mut AppState, glb: &str, shader: &str) {
    let g = glb.trim();
    let s = shader.trim();
    if g.is_empty()
        || g.starts_with('-')
        || g.chars().any(|c| c.is_control())
        || s.starts_with('-')
        || s.chars().any(|c| c.is_control())
    {
        st.toast("Refusing malformed /view glb or shader argument.", false);
        return;
    }
    let resolved = if Path::new(g).is_absolute() {
        PathBuf::from(g)
    } else {
        st.cwd.join(g)
    };
    if prom_core::is_sensitive_credential_path(&resolved) {
        st.toast(format!("Refusing /view on credential path `{g}`."), false);
        return;
    }
    let eff_shader = if s.is_empty() { "default" } else { s };
    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "prom".to_string());
    match spawn_detached_terminal(&format!("Prometheus 3D — {g}"), &[exe, "view".into(), g.into(), "--shader".into(), eff_shader.into()]) {
        Ok(via) => {
            let msg = format!("Spawned live 3D viewer ({via}): {glb}");
            st.cua_log.push(msg.clone());
            st.log_event(msg.clone());
            st.toast(msg, true);
        }
        Err(e) => st.toast(format!("viewer spawn failed: {e}"), false),
    }
}

pub(super) fn set_layout(st: &mut AppState, next: LayoutMode) {
    if st.layout != next {
        st.prev_layout = st.layout;
        st.layout = next;
    }
    st.log_event(format!("layout -> {}", next.as_str()));
    st.toast(format!("Layout -> {} (Alt+L cycles, Alt+Z zooms, Alt+-/= resizes)", next.as_str()), false);
}

pub(super) fn char_prefix(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

pub(super) fn byte_range_for_chars(s: &str, start_c: usize, end_c: usize) -> (usize, usize) {
    let sb = s.char_indices().nth(start_c).map(|(i, _)| i).unwrap_or(s.len());
    let eb = s.char_indices().nth(end_c).map(|(i, _)| i).unwrap_or(s.len());
    (sb, eb)
}

pub(super) fn close_comp(st: &mut AppState) {
    st.completions.clear();
    st.comp_open = false;
    st.comp_replace_len = 0;
    st.comp_selected = false;
    st.completion_idx = 0;
}

pub(super) fn apply_comp_token(st: &mut AppState, token: &str) {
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

pub(super) fn refresh_comp_menu(st: &mut AppState) {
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

pub(super) fn cycle_tab_completion(st: &mut AppState, forward: bool) {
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

pub(super) fn trigger_tab_completion(st: &mut AppState) -> bool {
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

pub(super) fn handle_command(st: &mut AppState, client: &LlmClient, tx: &mpsc::UnboundedSender<UiMsg>, raw: &str) {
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
        "/bench-models" => {
            let sub = rest.trim();
            if sub.is_empty() || sub == "report" {
                let tbl = format_bench_models_report(24, false);
                st.transcript.push(MainEntry { role: "sys", text: tbl, thinking: String::new() });
                st.full_dirty = true;
            } else if sub == "baselines" {
                let tbl = format_bench_models_report(0, true);
                st.transcript.push(MainEntry { role: "sys", text: tbl, thinking: String::new() });
                st.full_dirty = true;
            } else if let Some(spec) = sub.strip_prefix("add-baseline ") {
                let msg = match parse_and_save_external_baseline(spec) {
                    Ok(ok_m) | Err(ok_m) => ok_m,
                };
                st.transcript.push(MainEntry { role: "sys", text: msg, thinking: String::new() });
                st.full_dirty = true;
            } else {
                let toks: Vec<&str> = sub.split_whitespace().collect();
                let mut mode = prom_core::EvalMode::Ab;
                let mut spec_models: Vec<String> = Vec::new();
                for tok in toks {
                    match tok {
                        "run" => {}
                        "raw" | "harness" | "ab" => mode = prom_core::EvalMode::parse(tok),
                        other => {
                            for m in other.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                spec_models.push(m.to_string());
                            }
                        }
                    }
                }
                let eps = if spec_models.is_empty() {
                    vec![st.main_ep.clone()]
                } else {
                    spec_models.into_iter().map(|m| st.resolve_endpoint_spec(&m)).collect()
                };
                let c_bg = client.clone();
                let tx_bg = tx.clone();
                st.toast(format!("Running /bench-models ({}, {} endpoint(s))...", mode.as_str(), eps.len()), true);
                tokio::spawn(async move {
                    match prom_agent::run_model_eval_suite(
                        &c_bg,
                        &eps,
                        mode,
                        prom_agent::EvalTaskFilter::All,
                        8,
                    )
                    .await
                    {
                        Ok(runs) => {
                            let bl = prom_core::load_external_baselines(&prom_core::default_external_baselines_path());
                            let tbl = prom_core::format_eval_comparison_table(&runs, &bl);
                            let _ = tx_bg.send(UiMsg::CmdDone {
                                label: "bench-models".into(),
                                output: tbl,
                                ok: true,
                            });
                        }
                        Err(e) => {
                            let _ = tx_bg.send(UiMsg::CmdDone {
                                label: "bench-models".into(),
                                output: format!("bench-models error: {e}"),
                                ok: false,
                            });
                        }
                    }
                });
            }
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
            let txt = rest.trim().to_string();
            if txt.is_empty() {
                st.toast("Usage: /speak [female:|male:|fr:] <text or @file>", false);
            } else {
                let api_key = st.api_key.clone();
                let cl = client.clone();
                let tx_t = tx.clone();
                let vpn = st.vpn_mode;
                st.toast("Synthesizing speech...", false);
                tokio::spawn(async move {
                    let txt_local = txt.clone();
                    let local_res = tokio::task::spawn_blocking(move || run_speak_cmd(&txt_local))
                        .await
                        .unwrap_or_else(|_| "NO_LOCAL_TTS".into());
                    if local_res != "NO_LOCAL_TTS" {
                        let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: local_res, ok: true });
                    } else if let Some(key) = api_key {
                        let dst = PathBuf::from("/tmp/prom_tts.mp3");
                        match cl.cloud_tts(&txt, &dst, &key, vpn).await {
                            Ok(()) => {
                                let _ = std::process::Command::new("mpv").args(["--no-video", &dst.to_string_lossy()]).spawn();
                                let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: format!("Cloud TTS saved -> {}", dst.display()), ok: true });
                            }
                            Err(e) => { let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: format!("TTS error: {e}"), ok: false }); }
                        }
                    } else {
                        let _ = tx_t.send(UiMsg::CmdDone { label: "speak".into(), output: "No local TTS (`kokoro`/`piper`/`espeak-ng`) and no NanoGPT key.".into(), ok: false });
                    }
                });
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
            let trimmed = rest.trim();
            if let Some(sub_raw) = trimmed
                .strip_prefix("mic")
                .map(str::trim)
                .filter(|_| trimmed.eq_ignore_ascii_case("mic") || trimmed.to_ascii_lowercase().starts_with("mic "))
            {
                if sub_raw.is_empty() || sub_raw.eq_ignore_ascii_case("list") || sub_raw.eq_ignore_ascii_case("all") {
                    let include_monitors = sub_raw.eq_ignore_ascii_case("all");
                    let (def_name, sources) = list_audio_sources();
                    let saved = load_saved_voice_source();
                    let summary = format_audio_sources_summary(
                        &def_name,
                        saved.as_deref(),
                        &sources,
                        include_monitors,
                    );
                    st.transcript.push(MainEntry { role: "sys", text: summary, thinking: String::new() });
                    st.full_dirty = true;
                    st.toast(format!("Listed {} audio source(s)", sources.len()), false);
                } else if let Some(test_arg) = sub_raw
                    .strip_prefix("test")
                    .map(str::trim)
                    .filter(|_| sub_raw.eq_ignore_ascii_case("test") || sub_raw.to_ascii_lowercase().starts_with("test "))
                {
                    let secs = test_arg.parse::<u64>().unwrap_or(2);
                    let tx_v = tx.clone();
                    st.toast(format!("Probing mic noise floor & SNR ({secs}s)..."), true);
                    tokio::spawn(async move {
                        let (ok, output) = match probe_audio_source(secs).await {
                            Ok(s) => (true, s),
                            Err(e) => (false, format!("Mic probe failed: {e}")),
                        };
                        let _ = tx_v.send(UiMsg::CmdDone {
                            label: "voice mic test".into(),
                            output,
                            ok,
                        });
                    });
                } else {
                    match select_audio_source(sub_raw) {
                        Ok(msg) => {
                            st.transcript.push(MainEntry { role: "sys", text: msg.clone(), thinking: String::new() });
                            st.full_dirty = true;
                            st.toast(msg, true);
                        }
                        Err(e) => {
                            st.transcript.push(MainEntry { role: "sys", text: format!("Mic error: {e}"), thinking: String::new() });
                            st.full_dirty = true;
                            st.toast(format!("Mic error: {e}"), false);
                        }
                    }
                }
                return;
            }
            if trimmed.eq_ignore_ascii_case("status") {
                st.transcript.push(MainEntry { role: "sys", text: voice_status_summary(), thinking: String::new() });
                st.full_dirty = true;
                return;
            }
            if let Some(lang_arg) = trimmed
                .strip_prefix("lang")
                .map(str::trim)
                .filter(|_| trimmed.eq_ignore_ascii_case("lang") || trimmed.to_ascii_lowercase().starts_with("lang "))
            {
                let msg = if lang_arg.is_empty() {
                    voice_status_summary()
                } else {
                    save_voice_lang(lang_arg).unwrap_or_else(|e| format!("Lang error: {e}"))
                };
                st.transcript.push(MainEntry { role: "sys", text: msg.clone(), thinking: String::new() });
                st.full_dirty = true;
                st.toast(msg.lines().next().unwrap_or("Voice lang updated").to_string(), true);
                return;
            }
            if let Some(eng_arg) = trimmed
                .strip_prefix("engine")
                .map(str::trim)
                .filter(|_| trimmed.eq_ignore_ascii_case("engine") || trimmed.to_ascii_lowercase().starts_with("engine "))
            {
                let msg = if eng_arg.is_empty() {
                    voice_status_summary()
                } else {
                    save_voice_engine(eng_arg).unwrap_or_else(|e| format!("Engine error: {e}"))
                };
                st.transcript.push(MainEntry { role: "sys", text: msg.clone(), thinking: String::new() });
                st.full_dirty = true;
                st.toast(msg.lines().next().unwrap_or("Voice engine updated").to_string(), true);
                return;
            }
            if let Some(tier_arg) = trimmed
                .strip_prefix("setup")
                .map(str::trim)
                .filter(|_| trimmed.eq_ignore_ascii_case("setup") || trimmed.to_ascii_lowercase().starts_with("setup "))
            {
                let tier = if tier_arg.is_empty() { "turbo".to_string() } else { tier_arg.to_string() };
                let tx_v = tx.clone();
                st.toast(format!("Installing Whisper `{tier}` into ~/.cache/whisper..."), true);
                tokio::spawn(async move {
                    let (ok, output) = match setup_whisper_model(&tier).await {
                        Ok(s) => (true, s),
                        Err(e) => (false, format!("Voice setup failed: {e}")),
                    };
                    let _ = tx_v.send(UiMsg::CmdDone {
                        label: format!("voice setup {tier}"),
                        output,
                        ok,
                    });
                });
                return;
            }
            let secs = trimmed.parse::<u64>().unwrap_or(15);
            let tx_v = tx.clone();
            st.toast(format!("Listening (studio PCM + speech-band VAD, max {secs}s)..."), true);
            tokio::spawn(async move {
                match record_and_transcribe_voice(secs).await {
                    Ok(txt) => { let _ = tx_v.send(UiMsg::VoiceTranscribed(Ok(txt))); }
                    Err(e) => { let _ = tx_v.send(UiMsg::VoiceTranscribed(Err(e.to_string()))); }
                }
            });
        }
        "/argus" => {
            let trimmed = rest.trim();
            let obs = prom_cua::capture_argus_observation();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("status") {
                let ui_desc = obs
                    .ui_snapshot
                    .as_ref()
                    .map(|u| format!("{} ({} nodes, tab={})", u.surface, u.nodes.len(), u.active_tab))
                    .unwrap_or_else(|| format!("offline ({})", obs.ui_socket));
                let win_desc = obs
                    .active_window
                    .as_ref()
                    .map(|w| format!("{} - {}", w.class, w.title))
                    .unwrap_or_else(|| "none".into());
                st.transcript.push(MainEntry {
                    role: "sys",
                    text: format!(
                        "ARGUS [hash={:#x}]\n  UI: {ui_desc}\n  Active window: {win_desc} ({} total windows)\n  Cursor: {:?}",
                        obs.state_hash,
                        obs.windows.len(),
                        obs.cursor
                    ),
                    thinking: String::new(),
                });
                st.full_dirty = true;
                st.toast("Argus snapshot captured", true);
            } else if let Some(target) = trimmed.strip_prefix("cue ").map(str::trim).filter(|s| !s.is_empty()) {
                let bounds = prom_cua::resolve_target_bounds(&obs, target);
                prom_cua::emit_argus_cue(
                    &prom_cua::ArgusOverlayCue {
                        ts_ms: obs.ts_ms,
                        active: true,
                        mode: "cue".into(),
                        label: format!("Target {target}"),
                        bounds,
                        cursor: obs.cursor,
                        action: None,
                    },
                    st.osd_enabled,
                );
                st.transcript.push(MainEntry {
                    role: "sys",
                    text: format!("Argus overlay cue -> `{target}` bounds={bounds:?}"),
                    thinking: String::new(),
                });
                st.full_dirty = true;
                st.toast(format!("Argus cue: {target}"), true);
            } else {
                let ctx = prom_cua::build_argus_prompt_context(&obs, trimmed);
                spawn_main_turn(st, client.clone(), tx.clone(), ctx);
            }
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
            let target = rest.trim();
            if target.is_empty() || target.chars().any(|c| c.is_control()) {
                st.toast("Usage: /open <file|https-url>", false);
            } else if target.contains("://") && prom_agent::validate_public_http_url(target).is_err() {
                st.toast("Refusing non-public/unsafe URL in /open.", false);
            } else if !target.contains("://") && {
                let p = if Path::new(target).is_absolute() {
                    PathBuf::from(target)
                } else {
                    st.cwd.join(target)
                };
                prom_core::is_sensitive_credential_path(&p)
            } {
                st.toast("Refusing /open on sensitive credential path.", false);
            } else if let Ok(mut ch) = std::process::Command::new("xdg-open")
                .args(["--", target])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                std::thread::spawn(move || {
                    let _ = ch.wait();
                });
                st.toast(format!("Opened {target}"), false);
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

