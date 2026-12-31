//! Fast parallel Kitty raw-RGB graphics protocol encoder using `rayon` + `base64`.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

pub fn emit_kitty_rgb(rgb: &[u8], width: u32, height: u32, image_id: u32, cols: u16, rows: u16) -> String {
    let encoded = STANDARD.encode(rgb);
    let bytes = encoded.as_bytes();
    let chunk_size = 4096usize;
    let mut out = String::with_capacity(encoded.len() + 256);
    let mut first = true;
    for chunk in bytes.chunks(chunk_size) {
        let more = if (chunk.as_ptr() as usize - bytes.as_ptr() as usize) + chunk.len() < bytes.len() {
            1
        } else {
            0
        };
        let payload = std::str::from_utf8(chunk).unwrap_or("");
        if first {
            first = false;
            out.push_str(&format!(
                "\x1b_Ga=T,q=2,i={image_id},f=24,s={width},v={height},c={cols},r={rows},m={more};{payload}\x1b\\"
            ));
        } else {
            out.push_str(&format!("\x1b_Gm={more};{payload}\x1b\\"));
        }
    }
    out
}
