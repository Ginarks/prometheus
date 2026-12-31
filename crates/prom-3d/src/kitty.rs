//! Fast Kitty Graphics Protocol (`C=1`, in-place `i`/`p` replacement) + 24-bit ANSI half-block emitter.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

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

/// Delete a Kitty graphics placement/image cleanly on viewer exit.
pub fn delete_kitty_image(image_id: u32) -> String {
    format!("\x1b_Ga=d,d=I,i={image_id},q=2\x1b\\")
}

/// Emit Kitty raw-RGB graphics chunks with cursor positioning `(pos_row, pos_col)` and `C=1` (no cursor jump).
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

/// Emit crisp 24-bit ANSI half-block (`▀`) fallback when Kitty graphics are unavailable.
pub fn emit_ansi_halfblock(
    rgb: &[u8],
    width: u32,
    height: u32,
    cols: u16,
    rows: u16,
    pos_row: u16,
    pos_col: u16,
) -> String {
    if width == 0 || height == 0 || cols == 0 || rows == 0 {
        return String::new();
    }
    let w = width as usize;
    let h = height as usize;
    let c = cols as usize;
    let r = rows as usize;
    let mut out = String::with_capacity(c * r * 24);
    for ry in 0..r {
        out.push_str(&format!("\x1b[{};{}H", pos_row + ry as u16, pos_col));
        let y_top = ((ry * 2) * h / (r * 2)).min(h - 1);
        let y_bot = ((ry * 2 + 1) * h / (r * 2)).min(h - 1);
        for cx in 0..c {
            let x = (cx * w / c).min(w - 1);
            let t = (y_top * w + x) * 3;
            let b = (y_bot * w + x) * 3;
            if t + 2 < rgb.len() && b + 2 < rgb.len() {
                out.push_str(&format!(
                    "\x1b[38;2;{};{};{};48;2;{};{};{}m▀",
                    rgb[t], rgb[t + 1], rgb[t + 2], rgb[b], rgb[b + 1], rgb[b + 2]
                ));
            }
        }
        out.push_str("\x1b[0m");
    }
    out
}
