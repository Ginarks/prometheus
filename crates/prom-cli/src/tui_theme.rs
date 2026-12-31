//! Shared zero-dependency terminal UI theme, pill widgets, and safe `poll()` raw-mode guard.
//!
//! Uses `libc::poll()` on `STDIN_FILENO` instead of setting `O_NONBLOCK` on the shared PTY file
//! description — preventing `EAGAIN` dropped frames on `STDOUT_FILENO` during `\x1b[?2026h`
//! synchronized updates in both `prom live` and `prom view`.

use std::io::{IsTerminal, Write};

use prom_core::OnlineMode;
use prom_cua::CuaSafetyPolicy;

/// RAII terminal raw-mode guard that never mutates `O_NONBLOCK` on the shared PTY fd.
pub struct TermRawGuard {
    fd: i32,
    orig: libc::termios,
    active: bool,
}

impl TermRawGuard {
    pub fn enter(disable_isig: bool) -> Self {
        let fd = libc::STDIN_FILENO;
        if !std::io::stdin().is_terminal() {
            return Self {
                fd,
                // SAFETY: zeroed termios ignored when active == false.
                orig: unsafe { std::mem::zeroed() },
                active: false,
            };
        }
        // SAFETY: fd is verified TTY STDIN_FILENO.
        unsafe {
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(fd, &mut orig) != 0 {
                return Self {
                    fd,
                    orig,
                    active: false,
                };
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            if disable_isig {
                raw.c_lflag &= !libc::ISIG;
                raw.c_iflag &= !(libc::IXON | libc::ICRNL);
            }
            raw.c_cc[libc::VMIN] = 1;
            raw.c_cc[libc::VTIME] = 0;
            libc::tcsetattr(fd, libc::TCSANOW, &raw);
            let _ = std::io::stdout().write_all(b"\x1b[?2004h");
            let _ = std::io::stdout().flush();
            Self {
                fd,
                orig,
                active: true,
            }
        }
    }
}

impl Drop for TermRawGuard {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: restores saved terminal mode on exit or panic unwind.
            unsafe {
                let _ = std::io::stdout().write_all(b"\x1b[?2004l");
                let _ = std::io::stdout().flush();
                libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
            }
        }
    }
}

/// Wait up to `timeout_ms` for input on `STDIN_FILENO` via `poll()`, then drain all immediately
/// readable bytes without ever putting `O_NONBLOCK` on the shared PTY file description.
pub fn drain_stdin_poll(timeout_ms: i32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 256];
    let mut wait = timeout_ms.max(0);
    loop {
        let mut pfd = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: valid pollfd pointer and count=1.
        let rc = unsafe { libc::poll(&mut pfd, 1, wait) };
        if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
            break;
        }
        // SAFETY: POLLIN signaled readable bytes on STDIN_FILENO; buf is valid.
        let n = unsafe { libc::read(libc::STDIN_FILENO, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            break;
        }
        out.extend_from_slice(&buf[..n as usize]);
        let in_paste = out.windows(6).any(|w| w == b"\x1b[200~")
            && !out.windows(6).any(|w| w == b"\x1b[201~");
        let cap = if in_paste { 65_536 } else { 4096 };
        if out.len() >= cap {
            break;
        }
        wait = if in_paste { 15 } else { 0 };
    }
    out
}

/// Query terminal geometry `(cols, rows)` cleanly with a sensible fallback.
pub fn query_winsize() -> (usize, usize) {
    // SAFETY: TIOCGWINSZ fills winsize for STDOUT_FILENO when attached to a TTY.
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col >= 40
            && ws.ws_row >= 12
        {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (120, 36)
}

pub fn short_model(id: &str) -> &str {
    id.strip_prefix("TEE/").unwrap_or(id)
}

pub fn format_ctx(ctx: u64) -> String {
    if ctx >= 1_000_000 {
        format!("{}M", ctx / 1_000_000)
    } else if ctx >= 1_000 {
        format!("{}k", ctx / 1_000)
    } else {
        "-".to_string()
    }
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

pub fn pad_to(s: &str, width: usize) -> String {
    let trunc = truncate_chars(s, width);
    let len = trunc.chars().count();
    if len < width {
        format!("{trunc}{}", " ".repeat(width - len))
    } else {
        trunc
    }
}

pub fn wrap_text(s: &str, width: usize) -> Vec<String> {
    let w = width.max(8);
    let mut lines = Vec::new();
    for para in s.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_len = 0usize;
        for word in para.split(' ') {
            let wlen = word.chars().count();
            if cur_len == 0 {
                if wlen <= w {
                    cur.push_str(word);
                    cur_len = wlen;
                } else {
                    let chars: Vec<char> = word.chars().collect();
                    for chunk in chars.chunks(w) {
                        lines.push(chunk.iter().collect());
                    }
                }
            } else if cur_len + 1 + wlen <= w {
                cur.push(' ');
                cur.push_str(word);
                cur_len += 1 + wlen;
            } else {
                lines.push(std::mem::take(&mut cur));
                cur_len = 0;
                if wlen <= w {
                    cur.push_str(word);
                    cur_len = wlen;
                } else {
                    let chars: Vec<char> = word.chars().collect();
                    for chunk in chars.chunks(w) {
                        lines.push(chunk.iter().collect());
                    }
                }
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

// --- Palette & Pills (cohesive slate/cyan/amber/emerald/crimson design language) ---

pub fn pill_mode(mode: OnlineMode) -> &'static str {
    match mode {
        OnlineMode::Online => "\x1b[48;5;24m\x1b[1;37m ONLINE \x1b[0m",
        OnlineMode::Hybrid => "\x1b[48;5;58m\x1b[1;37m HYBRID \x1b[0m",
        OnlineMode::Offline => "\x1b[48;5;22m\x1b[1;37m OFFLINE \x1b[0m",
    }
}

pub fn pill_cua(policy: CuaSafetyPolicy) -> &'static str {
    match policy {
        CuaSafetyPolicy::AllowInput => "\x1b[48;5;52m\x1b[1;37m CUA:LIVE \x1b[0m",
        _ => "\x1b[48;5;238m\x1b[1;37m CUA:DRY \x1b[0m",
    }
}

pub fn pill_badge(badge: &str) -> &'static str {
    match badge {
        "TEE" => "\x1b[1;36m[TEE]\x1b[0m",
        "LOCAL" => "\x1b[1;32m[LOCAL]\x1b[0m",
        "OK" => "\x1b[48;5;22m\x1b[1;37m OK \x1b[0m",
        "WARN" => "\x1b[48;5;58m\x1b[1;37m WARN \x1b[0m",
        "ERR" => "\x1b[48;5;52m\x1b[1;37m ERR \x1b[0m",
        _ => "\x1b[1;33m[REMOTE]\x1b[0m",
    }
}

pub fn pill_title(title: &str) -> String {
    format!("\x1b[48;5;31m\x1b[1;37m {title} \x1b[0m")
}

/// Format a crisp CLI banner header matching the `prom live` / `prom dash` slate top bar.
pub fn cli_header(title: &str, subtitle: &str) -> String {
    let badge = pill_title(title);
    if subtitle.is_empty() {
        format!("{badge}\x1b[48;5;235m\x1b[K\x1b[0m\n")
    } else {
        format!("{badge}\x1b[48;5;235m\x1b[38;5;252m  {subtitle}  \x1b[0m\n")
    }
}

/// Render a clean Unicode-bordered key-value summary card for CLI subcommands.
pub fn format_kv_card(title: &str, rows: &[(&str, String)], width: usize) -> String {
    let total_inner = width.clamp(40, 110); // columns strictly between │ and │
    let top_title = format!(" {title} ");
    let fill = total_inner.saturating_sub(top_title.chars().count() + 1);
    let mut out = format!(
        "\x1b[38;5;240m╭─\x1b[1;36m{top_title}\x1b[0m\x1b[38;5;240m{}╮\x1b[0m\n",
        "─".repeat(fill)
    );
    let key_w = rows
        .iter()
        .map(|(k, _)| k.chars().count())
        .max()
        .unwrap_or(8)
        .min(24);
    for (k, v) in rows {
        // " " + key_w + "  " + val_w + " " == total_inner
        let val_w = total_inner.saturating_sub(key_w + 4);
        let line = format!(
            "\x1b[38;5;240m│\x1b[0m \x1b[38;5;110m{}\x1b[0m  {} \x1b[38;5;240m│\x1b[0m\n",
            pad_to(k, key_w),
            pad_to(v, val_w)
        );
        out.push_str(&line);
    }
    out.push_str(&format!("\x1b[38;5;240m╰{}╯\x1b[0m\n", "─".repeat(total_inner)));
    out
}

/// Tokenized key events decoded cleanly from a raw stdin chunk (supports fast typing, pastes,
/// Vim/Emacs `Ctrl-*` and `Alt-*`/`Meta-*` chords, arrows, and function keys).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Key {
    Char(char),
    Alt(char),
    AltEnter,
    AltBackspace,
    Enter,
    Backspace,
    Delete,
    Tab,
    BackTab,
    Esc,
    CtrlC,
    CtrlD,
    CtrlA,
    CtrlE,
    CtrlU,
    CtrlW,
    CtrlB,
    CtrlF,
    CtrlG,
    CtrlK,
    CtrlL,
    CtrlN,
    CtrlP,
    CtrlR,
    CtrlY,
    CtrlZ,
    CtrlUnderscore,
    Up,
    Down,
    Left,
    Right,
    CtrlUp,
    CtrlDown,
    CtrlLeft,
    CtrlRight,
    Home,
    End,
    PageUp,
    PageDown,
    F(u8),
    Paste(String),
}

/// Parse an entire raw byte buffer into ordered `Key` events without dropping trailing characters.
pub fn parse_keys(bytes: &[u8]) -> Vec<Key> {
    let mut keys = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x1b {
            let rest = &bytes[i..];
            if rest.len() == 1 {
                keys.push(Key::Esc);
                i += 1;
                continue;
            }
            if rest.starts_with(b"\x1b[200~") {
                if let Some(rel_end) = rest[6..].windows(6).position(|w| w == b"\x1b[201~") {
                    let pasted = String::from_utf8_lossy(&rest[6..6 + rel_end]).into_owned();
                    keys.push(Key::Paste(pasted));
                    i += 6 + rel_end + 6;
                } else {
                    let pasted = String::from_utf8_lossy(&rest[6..]).into_owned();
                    keys.push(Key::Paste(pasted));
                    i = bytes.len();
                }
                continue;
            }
            if rest.starts_with(b"\x1b[201~") {
                i += 6;
                continue;
            }
            if rest.len() >= 3 && rest[1] == b'O' {
                let matched = match rest[2] {
                    b'P' => Some(Key::F(1)),
                    b'Q' => Some(Key::F(2)),
                    b'R' => Some(Key::F(3)),
                    b'S' => Some(Key::F(4)),
                    b'A' => Some(Key::Up),
                    b'B' => Some(Key::Down),
                    b'C' => Some(Key::Right),
                    b'D' => Some(Key::Left),
                    b'H' => Some(Key::Home),
                    b'F' => Some(Key::End),
                    _ => None,
                };
                if let Some(k) = matched {
                    keys.push(k);
                    i += 3;
                    continue;
                }
            }
            if rest.len() >= 3 && rest[1] == b'[' {
                // Match ANSI/ECMA-48 CSI sequences cleanly (including `<` SGR mouse & `?` private modes).
                let mut end = 2;
                while end < rest.len() && (0x20..=0x3f).contains(&rest[end]) {
                    end += 1;
                }
                if end < rest.len() && (0x40..=0x7e).contains(&rest[end]) {
                    let seq = &rest[2..=end];
                    match seq {
                        b"A" => keys.push(Key::Up),
                        b"B" => keys.push(Key::Down),
                        b"C" => keys.push(Key::Right),
                        b"D" => keys.push(Key::Left),
                        b"Z" => keys.push(Key::BackTab),
                        b"1;5A" | b"5A" => keys.push(Key::CtrlUp),
                        b"1;5B" | b"5B" => keys.push(Key::CtrlDown),
                        b"1;5C" | b"5C" => keys.push(Key::CtrlRight),
                        b"1;5D" | b"5D" => keys.push(Key::CtrlLeft),
                        b"13;2u" | b"13;5u" | b"27;2;13~" | b"27;5;13~" => keys.push(Key::AltEnter),
                        b"H" | b"1~" | b"7~" => keys.push(Key::Home),
                        b"F" | b"4~" | b"8~" => keys.push(Key::End),
                        b"3~" => keys.push(Key::Delete),
                        b"5~" => keys.push(Key::PageUp),
                        b"6~" => keys.push(Key::PageDown),
                        b"11~" => keys.push(Key::F(1)),
                        b"12~" => keys.push(Key::F(2)),
                        b"13~" => keys.push(Key::F(3)),
                        b"14~" => keys.push(Key::F(4)),
                        b"15~" => keys.push(Key::F(5)),
                        b"17~" => keys.push(Key::F(6)),
                        b"18~" => keys.push(Key::F(7)),
                        b"19~" => keys.push(Key::F(8)),
                        b"20~" => keys.push(Key::F(9)),
                        b"21~" => keys.push(Key::F(10)),
                        b"23~" => keys.push(Key::F(11)),
                        b"24~" => keys.push(Key::F(12)),
                        _ => {}
                    }
                    i += end + 1;
                    continue;
                }
            }
            // Alt/Meta two-byte chords (`\x1b` + key)
            let next = rest[1];
            match next {
                b'\r' | b'\n' => {
                    keys.push(Key::AltEnter);
                    i += 2;
                    continue;
                }
                0x7f | 0x08 => {
                    keys.push(Key::AltBackspace);
                    i += 2;
                    continue;
                }
                0x20..=0x7e => {
                    keys.push(Key::Alt((next as char).to_ascii_lowercase()));
                    i += 2;
                    continue;
                }
                _ => {
                    keys.push(Key::Esc);
                    i += 1;
                    continue;
                }
            }
        }
        match b {
            b'\r' | b'\n' => {
                keys.push(Key::Enter);
                i += 1;
            }
            0x7f | 0x08 => {
                keys.push(Key::Backspace);
                i += 1;
            }
            b'\t' => {
                keys.push(Key::Tab);
                i += 1;
            }
            0x01 => {
                keys.push(Key::CtrlA);
                i += 1;
            }
            0x02 => {
                keys.push(Key::CtrlB);
                i += 1;
            }
            0x03 => {
                keys.push(Key::CtrlC);
                i += 1;
            }
            0x04 => {
                keys.push(Key::CtrlD);
                i += 1;
            }
            0x05 => {
                keys.push(Key::CtrlE);
                i += 1;
            }
            0x06 => {
                keys.push(Key::CtrlF);
                i += 1;
            }
            0x07 => {
                keys.push(Key::CtrlG);
                i += 1;
            }
            0x0b => {
                keys.push(Key::CtrlK);
                i += 1;
            }
            0x0c => {
                keys.push(Key::CtrlL);
                i += 1;
            }
            0x0e => {
                keys.push(Key::CtrlN);
                i += 1;
            }
            0x10 => {
                keys.push(Key::CtrlP);
                i += 1;
            }
            0x12 => {
                keys.push(Key::CtrlR);
                i += 1;
            }
            0x15 => {
                keys.push(Key::CtrlU);
                i += 1;
            }
            0x17 => {
                keys.push(Key::CtrlW);
                i += 1;
            }
            0x19 => {
                keys.push(Key::CtrlY);
                i += 1;
            }
            0x1a => {
                keys.push(Key::CtrlZ);
                i += 1;
            }
            0x1f => {
                keys.push(Key::CtrlUnderscore);
                i += 1;
            }
            0x20..=0x7e => {
                keys.push(Key::Char(b as char));
                i += 1;
            }
            _ if b >= 0x80 => {
                let rest_str = String::from_utf8_lossy(&bytes[i..]);
                if let Some(ch) = rest_str.chars().next() {
                    if !ch.is_control() && ch != '\u{FFFD}' {
                        keys.push(Key::Char(ch));
                    }
                    i += ch.len_utf8().min(bytes.len() - i).max(1);
                } else {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_keys_handles_burst_typing_csi_and_utf8() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"hello \x1b[D!\x1b[15~");
        buf.extend_from_slice("é".as_bytes());
        buf.push(0x7f);
        buf.push(b'\r');
        let keys = parse_keys(&buf);
        assert_eq!(
            keys,
            vec![
                Key::Char('h'),
                Key::Char('e'),
                Key::Char('l'),
                Key::Char('l'),
                Key::Char('o'),
                Key::Char(' '),
                Key::Left,
                Key::Char('!'),
                Key::F(5),
                Key::Char('é'),
                Key::Backspace,
                Key::Enter,
            ]
        );
    }

    #[test]
    fn parse_keys_handles_standalone_esc() {
        assert_eq!(parse_keys(b"\x1b"), vec![Key::Esc]);
        assert_eq!(parse_keys(b"\x1b[H\x1b[F"), vec![Key::Home, Key::End]);
    }

    #[test]
    fn parse_keys_handles_alt_and_ctrl_chords() {
        assert_eq!(
            parse_keys(b"\x1bp\x1b1\x1b\r\x1b\x7f\x07\x1a\x1f\x0b\x19\x12\x1b[Z\x1b[1;5D\x1b[1;5C\x1b[13;2u\x1b[200~hello\nworld\x1b[201~"),
            vec![
                Key::Alt('p'),
                Key::Alt('1'),
                Key::AltEnter,
                Key::AltBackspace,
                Key::CtrlG,
                Key::CtrlZ,
                Key::CtrlUnderscore,
                Key::CtrlK,
                Key::CtrlY,
                Key::CtrlR,
                Key::BackTab,
                Key::CtrlLeft,
                Key::CtrlRight,
                Key::AltEnter,
                Key::Paste("hello\nworld".to_string()),
            ]
        );
    }

    #[test]
    fn parse_keys_handles_unterminated_paste_and_sgr_mouse_without_leak() {
        assert_eq!(
            parse_keys(b"\x1b[200~line1\nline2"),
            vec![Key::Paste("line1\nline2".to_string())]
        );
        assert_eq!(
            parse_keys(b"\x1b[201~\x1b[<0;12;5M\x1b[?1;2c\x1b[Ix"),
            vec![Key::Char('x')]
        );
    }
}
