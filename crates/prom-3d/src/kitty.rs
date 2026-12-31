//! Zero-copy POSIX SHM (`t=s`), double-buffered zlib (`a=t`+`o=z`), and row-diffed ANSI terminal emitters.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

use crate::png_enc::zlib_compress_fast;

/// Return `true` if stdout looks like a Kitty-Graphics-capable terminal (Kitty, Ghostty, WezTerm).
pub fn supports_kitty() -> bool {
    if std::env::var_os("KITTY_WINDOW_ID").is_some()
        || std::env::var_os("GHOSTTY_RESOURCES_DIR").is_some()
        || std::env::var_os("WEZTERM_EXECUTABLE").is_some()
    {
        return true;
    }
    let term = std::env::var("TERM").unwrap_or_default().to_ascii_lowercase();
    let prog = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    ["kitty", "ghostty", "wezterm"]
        .iter()
        .any(|k| term.contains(k) || prog.contains(k))
}

/// Return `true` when POSIX shared-memory (`t=s`) transfer to Kitty is safe (local Linux, non-SSH).
pub fn can_use_kitty_shm() -> bool {
    if std::env::var_os("SSH_TTY").is_some() || std::env::var_os("SSH_CONNECTION").is_some() {
        return false;
    }
    std::path::Path::new("/dev/shm").is_dir()
}

/// Delete a Kitty graphics placement/image cleanly on viewer exit.
pub fn delete_kitty_image(image_id: u32) -> String {
    format!("\x1b_Ga=d,d=I,i={image_id},q=2\x1b\\")
}

/// Clean up any leftover shared memory segments owned by this PID on exit.
pub fn cleanup_kitty_shm_for_pid() {
    let prefix = format!("prom_rs_{}_", std::process::id());
    if let Ok(entries) = std::fs::read_dir("/dev/shm") {
        for ent in entries.flatten() {
            if let Some(nm) = ent.file_name().to_str()
                && nm.starts_with(&prefix)
            {
                let _ = std::fs::remove_file(ent.path());
            }
        }
    }
}

/// Zero-copy POSIX shared-memory (`t=s`) frame emitter for local Kitty (~98 bytes/frame over PTY!).
/// Falls back to `None` if `shm_open` / `mmap` is unavailable in this environment.
#[allow(clippy::too_many_arguments)]
pub fn emit_kitty_shm(
    rgb: &[u8],
    width: u32,
    height: u32,
    image_id: u32,
    placement_id: u32,
    seq: u64,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
) -> Option<String> {
    let expected_len = (width as usize).saturating_mul(height as usize).saturating_mul(3);
    if width == 0 || height == 0 || rgb.len() != expected_len {
        return None;
    }
    let name_str = format!("/prom_rs_{}_{}", std::process::id(), seq);
    let c_name = std::ffi::CString::new(name_str.as_str()).ok()?;
    let len = rgb.len();

    // SAFETY: creates a fresh private shm object in /dev/shm, sizes & mmaps it, copies rgb, unmaps & closes.
    unsafe {
        let fd = libc::shm_open(
            c_name.as_ptr(),
            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
            0o600,
        );
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, len as libc::off_t) != 0 {
            libc::close(fd);
            libc::shm_unlink(c_name.as_ptr());
            return None;
        }
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        libc::close(fd);
        if ptr == libc::MAP_FAILED {
            libc::shm_unlink(c_name.as_ptr());
            return None;
        }
        std::ptr::copy_nonoverlapping(rgb.as_ptr(), ptr as *mut u8, len);
        libc::munmap(ptr, len);
    }

    // Kitty expects the shm name without leading slash (or accepts either; without leading '/' matches shm_open doc).
    let b64_name = STANDARD.encode(name_str.as_bytes());
    Some(format!(
        "\x1b[{pos_row};{pos_col}H\x1b_Ga=T,t=s,q=2,C=1,i={image_id},p={placement_id},f=24,s={width},v={height},c={cols},r={rows};{b64_name}\x1b\\"
    ))
}

/// Double-buffered atomic Kitty upload + swap over PTY (`a=t`+`o=z` -> `a=p` -> `a=d`).
#[allow(clippy::too_many_arguments)]
pub fn emit_kitty_double_buffered(
    rgb: &[u8],
    width: u32,
    height: u32,
    back_id: u32,
    old_front_id: Option<u32>,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
) -> String {
    let compressed = zlib_compress_fast(rgb);
    let encoded = STANDARD.encode(&compressed);
    let bytes = encoded.as_bytes();
    let chunk_size = 4096usize;
    let mut out = String::with_capacity(encoded.len() + 512);

    let mut first = true;
    for chunk in bytes.chunks(chunk_size) {
        let off = (chunk.as_ptr() as usize).saturating_sub(bytes.as_ptr() as usize);
        let more = if off + chunk.len() < bytes.len() { 1 } else { 0 };
        let payload = std::str::from_utf8(chunk).unwrap_or("");
        if first {
            first = false;
            out.push_str(&format!(
                "\x1b_Ga=t,q=2,i={back_id},f=24,o=z,s={width},v={height},m={more};{payload}\x1b\\"
            ));
        } else {
            out.push_str(&format!("\x1b_Gm={more};{payload}\x1b\\"));
        }
    }

    out.push_str(&format!(
        "\x1b[{pos_row};{pos_col}H\x1b_Ga=p,q=2,C=1,i={back_id},p=1,c={cols},r={rows}\x1b\\"
    ));
    if let Some(old_id) = old_front_id {
        out.push_str(&format!("\x1b_Ga=d,d=I,i={old_id},q=2\x1b\\"));
    }
    out
}

/// Emit Kitty raw-RGB graphics chunks with cursor positioning `(pos_row, pos_col)` and `C=1`.
#[allow(clippy::too_many_arguments)]
pub fn emit_kitty_rgb_at(
    rgb: &[u8],
    width: u32,
    height: u32,
    image_id: u32,
    placement_id: u32,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
) -> String {
    let encoded = STANDARD.encode(rgb);
    let bytes = encoded.as_bytes();
    let chunk_size = 4096usize;
    let mut out = String::with_capacity(encoded.len() + 256);
    if pos_row > 0 && pos_col > 0 {
        out.push_str(&format!("\x1b[{pos_row};{pos_col}H"));
    }
    let mut first = true;
    for chunk in bytes.chunks(chunk_size) {
        let off = (chunk.as_ptr() as usize).saturating_sub(bytes.as_ptr() as usize);
        let more = if off + chunk.len() < bytes.len() { 1 } else { 0 };
        let payload = std::str::from_utf8(chunk).unwrap_or("");
        if first {
            first = false;
            out.push_str(&format!(
                "\x1b_Ga=T,q=2,C=1,i={image_id},p={placement_id},f=24,s={width},v={height},c={cols},r={rows},m={more};{payload}\x1b\\"
            ));
        } else {
            out.push_str(&format!("\x1b_Gm={more};{payload}\x1b\\"));
        }
    }
    out
}

pub fn emit_kitty_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    image_id: u32,
    cols: u16,
    rows: u16,
) -> String {
    emit_kitty_rgb_at(rgb, width, height, image_id, 1, cols, rows, 0, 0)
}

/// Emit RLE-color-compressed & row-diffed 24-bit ANSI half-block (`▀`) frame.
/// Quantizes RGB lightly during animation if `quant_shift > 0` to cut redundant SGR escapes up to 4x!
#[allow(clippy::too_many_arguments)]
pub fn emit_ansi_halfblock_diff(
    rgb: &[u8],
    width: u32,
    height: u32,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
    quant_shift: u8,
    prev_rows: &mut Vec<String>,
) -> String {
    use std::fmt::Write;
    if width == 0 || height == 0 || cols == 0 || rows == 0 {
        return String::new();
    }
    let w = width as usize;
    let h = height as usize;
    let c = cols as usize;
    let r = rows as usize;
    if prev_rows.len() != r {
        *prev_rows = vec![String::new(); r];
    }

    let mask = if quant_shift == 0 { 0xFF } else { !((1u8 << quant_shift.min(4)) - 1) };
    let mut out = String::with_capacity(c * r * 6);
    let mut row_buf = String::with_capacity(c * 14);

    for (ry, prev_row) in prev_rows.iter_mut().enumerate().take(r) {
        row_buf.clear();
        let y_top = ((ry * 2) * h / (r * 2)).min(h - 1);
        let y_bot = ((ry * 2 + 1) * h / (r * 2)).min(h - 1);
        let mut last_fg: [u8; 3] = [255, 255, 255];
        let mut last_bg: [u8; 3] = [255, 255, 255];
        let mut have_state = false;

        for cx in 0..c {
            let x = (cx * w / c).min(w - 1);
            let t = (y_top * w + x) * 3;
            let b = (y_bot * w + x) * 3;
            if t + 2 >= rgb.len() || b + 2 >= rgb.len() {
                continue;
            }
            let fg = [rgb[t] & mask, rgb[t + 1] & mask, rgb[t + 2] & mask];
            let bg = [rgb[b] & mask, rgb[b + 1] & mask, rgb[b + 2] & mask];

            if !have_state {
                let _ = write!(
                    row_buf,
                    "\x1b[38;2;{};{};{};48;2;{};{};{}m",
                    fg[0], fg[1], fg[2], bg[0], bg[1], bg[2]
                );
                have_state = true;
            } else if fg != last_fg && bg != last_bg {
                let _ = write!(
                    row_buf,
                    "\x1b[38;2;{};{};{};48;2;{};{};{}m",
                    fg[0], fg[1], fg[2], bg[0], bg[1], bg[2]
                );
            } else if fg != last_fg {
                let _ = write!(row_buf, "\x1b[38;2;{};{};{}m", fg[0], fg[1], fg[2]);
            } else if bg != last_bg {
                let _ = write!(row_buf, "\x1b[48;2;{};{};{}m", bg[0], bg[1], bg[2]);
            }
            row_buf.push('▀');
            last_fg = fg;
            last_bg = bg;
        }
        row_buf.push_str("\x1b[0m");

        if *prev_row != row_buf {
            let _ = write!(out, "\x1b[{};{}H{}", pos_row + ry as u16, pos_col, row_buf);
            prev_row.clear();
            prev_row.push_str(&row_buf);
        }
    }
    out
}

pub fn emit_ansi_halfblock(
    rgb: &[u8],
    width: u32,
    height: u32,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
) -> String {
    let mut dummy = Vec::new();
    emit_ansi_halfblock_diff(rgb, width, height, cols, rows, pos_row, pos_col, 0, &mut dummy)
}
