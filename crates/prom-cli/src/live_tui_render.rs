//! TUI frame rendering, worker/inspector panels, syntax/selection highlighting & persistent prompt history.

use super::*;

pub(super) fn history_file_path() -> PathBuf {
    prometheus_config_dir()
        .map(|d| d.join("history.txt"))
        .unwrap_or_else(|| PathBuf::from("prom_history.txt"))
}

pub(super) fn load_persistent_history() -> Vec<String> {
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

pub(super) fn save_persistent_history(hist: &[String]) {
    let p = history_file_path();
    let start = hist.len().saturating_sub(200);
    let _ = prom_core::atomic_write_bytes_with_mode(
        &p,
        format!("{}\n", hist[start..].join("\n")).as_bytes(),
        Some(0o600),
    );
}

pub(super) fn build_main_lines(st: &AppState, inner_w: usize) -> Vec<(&'static str, String)> {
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

pub(super) fn render_left_cell_line(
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

pub(super) fn compute_left_window(st: &AppState, total: usize, vp_h: usize) -> (usize, usize) {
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

pub(super) fn selection_cols_for_line(st: &AppState, abs_line: usize, line_len: usize) -> Option<(usize, usize)> {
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

pub(super) fn build_workers_lines(st: &AppState, inner_w: usize) -> Vec<(&'static str, String)> {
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

pub(super) fn build_inspector_lines(st: &AppState, inner_w: usize, max_rows: usize) -> Vec<(&'static str, String)> {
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

pub(super) fn format_input_row(st: &AppState, cols: usize, rows: usize) -> String {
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

pub(super) fn tab_strip(st: &AppState, max_w: usize) -> (String, usize) {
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

pub(super) fn render_frame(st: &AppState, cols: usize, rows: usize) -> String {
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

