//! Vim/Emacs buffer navigation, cross-line word & bracket motions, right-tab actions, keybinds & clipboard.

use super::*;

pub(super) fn save_vim_preference(vim: bool) {
    let p = default_data_dir().join("settings.json");
    let mut val = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("keymap".into(), serde_json::Value::String(if vim { "vim" } else { "standard" }.into()));
    }
    if let Ok(pretty) = serde_json::to_string_pretty(&val) {
        let _ = prom_core::atomic_write_bytes_with_mode(&p, format!("{pretty}\n").as_bytes(), Some(0o600));
    }
}

pub(super) fn vim_char_class(c: char) -> u8 {
    if c.is_whitespace() {
        0
    } else if c.is_alphanumeric() || c == '_' {
        1
    } else {
        2
    }
}

pub(super) fn buf_char_at(lines: &[String], l: usize, c: usize) -> Option<char> {
    lines.get(l).and_then(|s| s.chars().nth(c))
}

pub(super) fn step_buf_backward(lines: &[String], l: &mut usize, c: &mut usize) -> bool {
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

pub(super) fn step_buf_forward(lines: &[String], l: &mut usize, c: &mut usize) -> bool {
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
pub(super) fn move_buf_word(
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

pub(super) fn find_char_in_line(line: &str, col: usize, mode: char, target: char) -> Option<usize> {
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

pub(super) fn match_bracket_in_line(line: &str, col: usize) -> Option<usize> {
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

pub(super) fn key_to_token(key: &Key) -> String {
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

pub(super) fn right_tab_list_len(st: &AppState) -> usize {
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

pub(super) fn active_tab_cursor_mut(st: &mut AppState) -> &mut usize {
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

pub(super) fn execute_right_tab_action(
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

pub(super) fn execute_keybind_target(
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

pub(super) fn format_osc52_sequence(txt: &str, in_tmux: bool) -> String {
    let b64 = STANDARD.encode(txt.as_bytes());
    if in_tmux {
        format!("\x1bPtmux;\x1b\x1b]52;c;{b64}\x07\x1b\\")
    } else {
        format!("\x1b]52;c;{b64}\x07")
    }
}

pub(super) fn copy_to_clipboard(txt: &str, out_io: &mut std::io::Stdout) {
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

pub(super) fn extract_visual_selection(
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
