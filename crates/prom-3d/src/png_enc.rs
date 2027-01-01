//! Pure-Rust PNG & RFC 1950 zlib / RFC 1951 fixed-Huffman LZ77 encoder (zero dependencies).

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b): (u32, u32) = (1, 0);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, val: u32, n: u32) {
        self.bit_buf |= (val as u64) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.buf.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    #[inline]
    fn write_huff_msb(&mut self, code: u16, bits: u32) {
        let mut rev = 0u32;
        for i in 0..bits {
            if (code & (1 << (bits - 1 - i))) != 0 {
                rev |= 1 << i;
            }
        }
        self.write_bits_lsb(rev, bits);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_cnt > 0 {
            self.buf.push((self.bit_buf & 0xFF) as u8);
        }
        self.buf
    }
}

#[inline]
fn encode_fixed_lit(bw: &mut BitWriter, sym: u16) {
    if sym <= 143 {
        bw.write_huff_msb(0x30 + sym, 8);
    } else if sym <= 255 {
        bw.write_huff_msb(0x190 + (sym - 144), 9);
    } else if sym <= 279 {
        bw.write_huff_msb(sym - 256, 7);
    } else {
        bw.write_huff_msb(0xC0 + (sym - 280), 8);
    }
}

#[inline]
fn emit_match(bw: &mut BitWriter, len: usize, dist: usize) {
    // RFC 1951 length base/extra tables
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut li = 28usize;
    for (idx, &b) in LEN_BASE.iter().enumerate() {
        let next = LEN_BASE.get(idx + 1).copied().unwrap_or(259);
        if len >= b as usize && len < next as usize {
            li = idx;
            break;
        }
    }
    encode_fixed_lit(bw, 257 + li as u16);
    if LEN_EXTRA[li] > 0 {
        bw.write_bits_lsb((len - LEN_BASE[li] as usize) as u32, LEN_EXTRA[li]);
    }

    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    let mut di = 29usize;
    for (idx, &b) in DIST_BASE.iter().enumerate() {
        let next = DIST_BASE.get(idx + 1).copied().unwrap_or(32769);
        if dist >= b as usize && dist < next as usize {
            di = idx;
            break;
        }
    }
    bw.write_huff_msb(di as u16, 5);
    if DIST_EXTRA[di] > 0 {
        bw.write_bits_lsb((dist - DIST_BASE[di] as usize) as u32, DIST_EXTRA[di]);
    }
}

/// Fast pure-Rust RFC 1950 zlib + RFC 1951 fixed-Huffman LZ77 compressor (3x–6x smaller on 3D frames).
pub fn zlib_compress_fast(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(data.len() / 2 + 64);
    bw.buf.extend_from_slice(&[0x78, 0x5E]); // CMF=8, FLG=default zlib header
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (fixed Huffman)

    const HASH_SZ: usize = 8192;
    let mut head = vec![u32::MAX; HASH_SZ];
    let mut i = 0usize;
    let n = data.len();

    while i < n {
        let mut match_len = 0usize;
        let mut match_dist = 0usize;

        if i + 3 <= n {
            let h = (((data[i] as usize) << 10) ^ ((data[i + 1] as usize) << 5) ^ (data[i + 2] as usize))
                & (HASH_SZ - 1);
            let prev = head[h];
            head[h] = i as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist > 0 && dist <= 32768 && data[p] == data[i] && data[p + 1] == data[i + 1] && data[p + 2] == data[i + 2] {
                    let max_l = (n - i).min(258);
                    let mut l = 3usize;
                    while l < max_l && data[p + l] == data[i + l] {
                        l += 1;
                    }
                    match_len = l;
                    match_dist = dist;
                }
            }
        }

        if match_len >= 3 {
            emit_match(&mut bw, match_len, match_dist);
            i += match_len;
        } else {
            encode_fixed_lit(&mut bw, data[i] as u16);
            i += 1;
        }
    }

    encode_fixed_lit(&mut bw, 256); // end-of-block
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

fn encode_png_with_type(width: u32, height: u32, pixels: &[u8], color_type: u8, bpp: usize) -> Vec<u8> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let Some(expected) = w.checked_mul(h).and_then(|px| px.checked_mul(bpp)) else {
        return Vec::new();
    };
    if pixels.len() < expected {
        return Vec::new();
    }
    let row_bytes = 1 + w * bpp;
    let mut raw = Vec::with_capacity(h * row_bytes);
    for y in 0..h {
        raw.push(0); // filter type 0
        raw.extend_from_slice(&pixels[y * w * bpp..(y + 1) * w * bpp]);
    }
    let zlib = zlib_compress_fast(&raw);

    let mut png = Vec::with_capacity(zlib.len() + 128);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png_with_type(width, height, rgb, 2, 3)
}

pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode_png_with_type(width, height, rgba, 6, 4)
}
