//! Pure-Rust PNG decoder (RFC 1950 zlib + RFC 1951 deflate stored/fixed/dynamic Huffman
//! + all 5 PNG scanline filters + all standard color types, bit depths & Adam7 interlacing).

use anyhow::{Result, bail};

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, min_bits: u32) {
        while self.bit_cnt < min_bits && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            bail!("unexpected EOF in deflate bitstream");
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    /// Discard remaining bits in the current partial byte and rewind any pre-fetched whole bytes.
    fn align_byte(&mut self) {
        let partial = self.bit_cnt % 8;
        if partial > 0 {
            self.bit_buf >>= partial;
            self.bit_cnt -= partial;
        }
        let whole_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= whole_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16> {
        if self.pos + 2 > self.data.len() {
            bail!("unexpected EOF reading stored block length");
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_bytes_aligned(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.pos + len > self.data.len() {
            bail!("unexpected EOF reading stored block payload");
        }
        let s = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }
}

const MAX_BITS: usize = 15;
const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: u64 = (FAST_SIZE as u64) - 1;

struct HuffmanTree {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
    /// Fast lookup table for codes of length <= FAST_BITS.
    /// Entry format: `(symbol << 4) | code_len` if non-zero, or `0` if length > FAST_BITS / invalid.
    fast: Vec<u32>,
}

fn bit_reverse(mut code: u32, bits: u32) -> u32 {
    let mut rev = 0u32;
    for _ in 0..bits {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
    }
    rev
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            let l = len as usize;
            if l > MAX_BITS {
                bail!("Huffman code length {l} exceeds {MAX_BITS}");
            }
            if l > 0 {
                counts[l] += 1;
            }
        }

        // Check for oversubscribed tree (unless completely empty, e.g. unused dist tree).
        let total_syms: u16 = counts[1..].iter().sum();
        if total_syms == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                fast: vec![0; FAST_SIZE],
            });
        }

        let mut left: i32 = 1;
        for &c in &counts[1..] {
            left = (left << 1) - (c as i32);
            if left < 0 {
                bail!("oversubscribed Huffman tree in deflate stream");
            }
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        for bits in 1..MAX_BITS {
            offsets[bits + 1] = offsets[bits] + counts[bits];
        }

        let mut symbols = vec![0u16; total_syms as usize];
        let mut next_code = [0u32; MAX_BITS + 1];
        {
            let mut code = 0u32;
            for bits in 1..=MAX_BITS {
                code = (code + counts[bits - 1] as u32) << 1;
                next_code[bits] = code;
            }
        }

        let mut fast = vec![0u32; FAST_SIZE];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l == 0 {
                continue;
            }
            let idx = offsets[l] as usize;
            offsets[l] += 1;
            symbols[idx] = sym as u16;

            let code = next_code[l];
            next_code[l] += 1;
            if l <= FAST_BITS as usize {
                let rev = bit_reverse(code, l as u32) as usize;
                let step = 1usize << l;
                let entry = ((sym as u32) << 4) | (l as u32);
                let mut slot = rev;
                while slot < FAST_SIZE {
                    fast[slot] = entry;
                    slot += step;
                }
            }
        }

        Ok(Self {
            counts,
            symbols,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        br.fill(MAX_BITS as u32);
        if br.bit_cnt >= FAST_BITS {
            let entry = self.fast[(br.bit_buf & FAST_MASK) as usize];
            if entry != 0 {
                let len = entry & 0x0F;
                br.bit_buf >>= len;
                br.bit_cnt -= len;
                return Ok((entry >> 4) as u16);
            }
        }

        // Canonical bit-by-bit fallback (handles codes > FAST_BITS and near-EOF).
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let sym_idx = (index + (code - first)) as usize;
                if sym_idx < self.symbols.len() {
                    return Ok(self.symbols[sym_idx]);
                }
                bail!("invalid Huffman symbol index");
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid Huffman code in deflate stream")
    }
}

fn fixed_huffman_trees() -> Result<(HuffmanTree, HuffmanTree)> {
    let mut lit_len = [0u8; 288];
    lit_len[0..=143].fill(8);
    lit_len[144..=255].fill(9);
    lit_len[256..=279].fill(7);
    lit_len[280..=287].fill(8);
    let dist = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit_len)?,
        HuffmanTree::from_lengths(&dist)?,
    ))
}

fn dynamic_huffman_trees(br: &mut BitReader<'_>) -> Result<(HuffmanTree, HuffmanTree)> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 288 || hdist > 32 {
        bail!("invalid dynamic Huffman counts hlit={hlit} hdist={hdist}");
    }

    let mut cl_lengths = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    bail!("deflate repeat code 16 with no previous length");
                };
                let rep = br.read_bits(2)? as usize + 3;
                if lengths.len() + rep > total {
                    bail!("deflate code-length repeat 16 overflows table");
                }
                lengths.extend(std::iter::repeat_n(prev, rep));
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if lengths.len() + rep > total {
                    bail!("deflate code-length repeat 17 overflows table");
                }
                lengths.extend(std::iter::repeat_n(0u8, rep));
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if lengths.len() + rep > total {
                    bail!("deflate code-length repeat 18 overflows table");
                }
                lengths.extend(std::iter::repeat_n(0u8, rep));
            }
            _ => bail!("invalid code-length symbol {sym}"),
        }
    }

    let lit_tree = HuffmanTree::from_lengths(&lengths[..hlit])?;
    let dist_tree = HuffmanTree::from_lengths(&lengths[hlit..])?;
    Ok((lit_tree, dist_tree))
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

fn inflate_zlib(zlib: &[u8], expected_size: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    if zlib.len() < 6 {
        bail!("zlib stream too short");
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 {
        bail!("unsupported zlib compression method {}", cmf & 0x0F);
    }
    if (cmf >> 4) > 7 {
        bail!("invalid zlib window size {}", cmf >> 4);
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        bail!("invalid zlib header checksum");
    }
    if (flg & 0x20) != 0 {
        bail!("zlib preset dictionary is not supported in PNG");
    }

    let max_out = expected_size.saturating_add(65_536);
    let mut out = Vec::with_capacity(expected_size);
    let mut br = BitReader::new(zlib, 2);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_le_aligned()?;
                let nlen = br.read_u16_le_aligned()?;
                if len != !nlen {
                    bail!("corrupt stored deflate block len={len} nlen={nlen}");
                }
                let payload = br.read_bytes_aligned(len as usize)?;
                if out.len() + payload.len() > max_out {
                    bail!("deflate output exceeds expected PNG buffer size");
                }
                out.extend_from_slice(payload);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_huffman_trees()?
                } else {
                    dynamic_huffman_trees(&mut br)?
                };
                loop {
                    let sym = lit_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_out {
                            bail!("deflate output exceeds expected PNG buffer size");
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let dsym = dist_tree.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            bail!("invalid deflate distance symbol {dsym}");
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            bail!("deflate back-reference dist={dist} exceeds output len={}", out.len());
                        }
                        if out.len() + length > max_out {
                            bail!("deflate output exceeds expected PNG buffer size");
                        }
                        let start = out.len() - dist;
                        if dist >= length {
                            out.extend_from_within(start..start + length);
                        } else {
                            for i in 0..length {
                                let b = out[start + i];
                                out.push(b);
                            }
                        }
                    } else {
                        bail!("invalid deflate literal/length symbol {sym}");
                    }
                }
            }
            _ => bail!("reserved deflate block type 3"),
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    if br.pos + 4 <= zlib.len() {
        let expected_adler = u32::from_be_bytes([
            zlib[br.pos],
            zlib[br.pos + 1],
            zlib[br.pos + 2],
            zlib[br.pos + 3],
        ]);
        let actual_adler = adler32(&out);
        if expected_adler != actual_adler {
            bail!(
                "zlib Adler-32 mismatch: expected 0x{expected_adler:08x}, got 0x{actual_adler:08x}"
            );
        }
    }

    Ok(out)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_pass(
    raw: &[u8],
    offset: &mut usize,
    pass_w: usize,
    pass_h: usize,
    channels: usize,
    bit_depth: usize,
) -> Result<Vec<u8>> {
    let bpp = (channels * bit_depth).div_ceil(8).max(1);
    let stride = (pass_w * channels * bit_depth).div_ceil(8);
    let needed = pass_h * (1 + stride);
    if *offset + needed > raw.len() {
        bail!(
            "truncated PNG scanlines: need {} bytes at offset {}, raw len {}",
            needed,
            *offset,
            raw.len()
        );
    }

    let mut out = vec![0u8; pass_h * stride];
    for y in 0..pass_h {
        let filter = raw[*offset];
        *offset += 1;
        let src = &raw[*offset..*offset + stride];
        *offset += stride;

        let row_start = y * stride;
        match filter {
            0 => {
                out[row_start..row_start + stride].copy_from_slice(src);
            }
            1 => {
                for i in 0..stride {
                    let a = if i >= bpp { out[row_start + i - bpp] } else { 0 };
                    out[row_start + i] = src[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..stride {
                    let b = if y > 0 { out[(y - 1) * stride + i] } else { 0 };
                    out[row_start + i] = src[i].wrapping_add(b);
                }
            }
            3 => {
                for i in 0..stride {
                    let a = if i >= bpp { out[row_start + i - bpp] } else { 0 };
                    let b = if y > 0 { out[(y - 1) * stride + i] } else { 0 };
                    let avg = (((a as u16) + (b as u16)) >> 1) as u8;
                    out[row_start + i] = src[i].wrapping_add(avg);
                }
            }
            4 => {
                for i in 0..stride {
                    let a = if i >= bpp { out[row_start + i - bpp] } else { 0 };
                    let b = if y > 0 { out[(y - 1) * stride + i] } else { 0 };
                    let c = if y > 0 && i >= bpp {
                        out[(y - 1) * stride + i - bpp]
                    } else {
                        0
                    };
                    out[row_start + i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            _ => bail!("invalid PNG scanline filter type {filter}"),
        }
    }
    Ok(out)
}

#[inline]
fn extract_subbyte_sample(row: &[u8], x: usize, bit_depth: usize) -> u8 {
    let ppb = 8 / bit_depth;
    let byte = row[x / ppb];
    let shift = 8 - bit_depth * ((x % ppb) + 1);
    let mask = ((1u16 << bit_depth) - 1) as u8;
    (byte >> shift) & mask
}

#[inline]
fn scale_subbyte_gray(val: u8, bit_depth: usize) -> u8 {
    match bit_depth {
        1 => if val != 0 { 255 } else { 0 },
        2 => val * 85,
        4 => val * 17,
        _ => val,
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_pass_to_rgba(
    scanlines: &[u8],
    pass_w: usize,
    pass_h: usize,
    color_type: u8,
    bit_depth: usize,
    channels: usize,
    palette: &[[u8; 3]],
    trns: &[u8],
    full_w: usize,
    x_start: usize,
    y_start: usize,
    x_step: usize,
    y_step: usize,
    rgba_out: &mut [u8],
) -> Result<()> {
    let stride = (pass_w * channels * bit_depth).div_ceil(8);
    let trns_gray16 = if color_type == 0 && trns.len() >= 2 {
        Some(u16::from_be_bytes([trns[0], trns[1]]))
    } else {
        None
    };
    let trns_rgb16 = if color_type == 2 && trns.len() >= 6 {
        Some([
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ])
    } else {
        None
    };

    for py in 0..pass_h {
        let row = &scanlines[py * stride..(py + 1) * stride];
        let dy = y_start + py * y_step;
        for px in 0..pass_w {
            let dx = x_start + px * x_step;
            let dst = (dy * full_w + dx) * 4;
            let pixel: [u8; 4] = match (color_type, bit_depth) {
                (0, 1 | 2 | 4) => {
                    let raw_v = extract_subbyte_sample(row, px, bit_depth);
                    let g = scale_subbyte_gray(raw_v, bit_depth);
                    let a = if trns_gray16 == Some(raw_v as u16) { 0 } else { 255 };
                    [g, g, g, a]
                }
                (0, 8) => {
                    let g = row[px];
                    let a = if trns_gray16 == Some(g as u16) { 0 } else { 255 };
                    [g, g, g, a]
                }
                (0, 16) => {
                    let v = u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]);
                    let g = (v >> 8) as u8;
                    let a = if trns_gray16 == Some(v) { 0 } else { 255 };
                    [g, g, g, a]
                }
                (2, 8) => {
                    let r = row[px * 3];
                    let g = row[px * 3 + 1];
                    let b = row[px * 3 + 2];
                    let a = if trns_rgb16 == Some([r as u16, g as u16, b as u16]) {
                        0
                    } else {
                        255
                    };
                    [r, g, b, a]
                }
                (2, 16) => {
                    let r16 = u16::from_be_bytes([row[px * 6], row[px * 6 + 1]]);
                    let g16 = u16::from_be_bytes([row[px * 6 + 2], row[px * 6 + 3]]);
                    let b16 = u16::from_be_bytes([row[px * 6 + 4], row[px * 6 + 5]]);
                    let a = if trns_rgb16 == Some([r16, g16, b16]) { 0 } else { 255 };
                    [(r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8, a]
                }
                (3, 1 | 2 | 4 | 8) => {
                    let idx = if bit_depth == 8 {
                        row[px] as usize
                    } else {
                        extract_subbyte_sample(row, px, bit_depth) as usize
                    };
                    let rgb = palette.get(idx).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(idx).copied().unwrap_or(255);
                    [rgb[0], rgb[1], rgb[2], a]
                }
                (4, 8) => {
                    let g = row[px * 2];
                    let a = row[px * 2 + 1];
                    [g, g, g, a]
                }
                (4, 16) => {
                    let g = row[px * 4];
                    let a = row[px * 4 + 2];
                    [g, g, g, a]
                }
                (6, 8) => [row[px * 4], row[px * 4 + 1], row[px * 4 + 2], row[px * 4 + 3]],
                (6, 16) => [row[px * 8], row[px * 8 + 2], row[px * 8 + 4], row[px * 8 + 6]],
                _ => bail!("unsupported PNG color_type={color_type} bit_depth={bit_depth}"),
            };
            rgba_out[dst..dst + 4].copy_from_slice(&pixel);
        }
    }
    Ok(())
}

/// Decode an in-memory PNG byte buffer into 8-bit RGBA pixels.
pub fn decode_png(bytes: &[u8]) -> Result<DecodedImage> {
    if bytes.len() < 8 || &bytes[..8] != PNG_SIG {
        bail!("invalid PNG signature");
    }

    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut seen_ihdr = false;

    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let tag: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            bail!("PNG chunk length overflow");
        };
        let Some(next_pos) = data_end.checked_add(4) else {
            bail!("PNG chunk CRC offset overflow");
        };
        if next_pos > bytes.len() {
            bail!("truncated PNG chunk {:?}", std::str::from_utf8(&tag).unwrap_or("????"));
        }
        let payload = &bytes[data_start..data_end];
        pos = next_pos;

        match &tag {
            b"IHDR" => {
                if payload.len() != 13 {
                    bail!("invalid IHDR length {}", payload.len());
                }
                width = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                height = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                bit_depth = payload[8];
                color_type = payload[9];
                let compression = payload[10];
                let filter_method = payload[11];
                interlace = payload[12];
                if width == 0 || height == 0 {
                    bail!("PNG has zero dimension {width}x{height}");
                }
                if (width as u64) * (height as u64) > 64 * 1024 * 1024 {
                    bail!("PNG dimensions {width}x{height} exceed 64MP safety limit");
                }
                if compression != 0 || filter_method != 0 || interlace > 1 {
                    bail!(
                        "unsupported PNG header params compression={compression} filter={filter_method} interlace={interlace}"
                    );
                }
                seen_ihdr = true;
            }
            b"PLTE" => {
                if payload.len() % 3 != 0 {
                    bail!("invalid PLTE chunk length {}", payload.len());
                }
                palette.clear();
                for &c in payload.as_chunks::<3>().0 {
                    palette.push(c);
                }
            }
            b"tRNS" => {
                trns.clear();
                trns.extend_from_slice(payload);
            }
            b"IDAT" => {
                if idat.len().saturating_add(payload.len()) > 64 * 1024 * 1024 {
                    bail!("PNG IDAT compressed stream exceeds 64 MiB safety limit");
                }
                idat.extend_from_slice(payload);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !seen_ihdr {
        bail!("PNG missing IHDR chunk");
    }
    if idat.is_empty() {
        bail!("PNG missing IDAT chunk");
    }

    let channels: usize = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => {
            if palette.is_empty() {
                bail!("indexed PNG missing PLTE chunk");
            }
            1
        }
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => bail!("invalid PNG color_type={color_type} bit_depth={bit_depth}"),
    };

    let w = width as usize;
    let h = height as usize;
    let bd = bit_depth as usize;

    let expected_raw = if interlace == 0 {
        h * (1 + (w * channels * bd).div_ceil(8))
    } else {
        const X_START: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y_START: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const X_STEP: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_STEP: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        let mut total = 0usize;
        for p in 0..7 {
            let pw = if w > X_START[p] {
                (w - X_START[p]).div_ceil(X_STEP[p])
            } else {
                0
            };
            let ph = if h > Y_START[p] {
                (h - Y_START[p]).div_ceil(Y_STEP[p])
            } else {
                0
            };
            if pw > 0 && ph > 0 {
                total += ph * (1 + (pw * channels * bd).div_ceil(8));
            }
        }
        total
    };

    let raw = inflate_zlib(&idat, expected_raw)?;
    let mut rgba = vec![0u8; w * h * 4];
    let mut raw_off = 0usize;

    if interlace == 0 {
        let scanlines = unfilter_pass(&raw, &mut raw_off, w, h, channels, bd)?;
        expand_pass_to_rgba(
            &scanlines,
            w,
            h,
            color_type,
            bd,
            channels,
            &palette,
            &trns,
            w,
            0,
            0,
            1,
            1,
            &mut rgba,
        )?;
    } else {
        const X_START: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y_START: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const X_STEP: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_STEP: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        for p in 0..7 {
            let pw = if w > X_START[p] {
                (w - X_START[p]).div_ceil(X_STEP[p])
            } else {
                0
            };
            let ph = if h > Y_START[p] {
                (h - Y_START[p]).div_ceil(Y_STEP[p])
            } else {
                0
            };
            if pw == 0 || ph == 0 {
                continue;
            }
            let scanlines = unfilter_pass(&raw, &mut raw_off, pw, ph, channels, bd)?;
            expand_pass_to_rgba(
                &scanlines,
                pw,
                ph,
                color_type,
                bd,
                channels,
                &palette,
                &trns,
                w,
                X_START[p],
                Y_START[p],
                X_STEP[p],
                Y_STEP[p],
                &mut rgba,
            )?;
        }
    }

    Ok(DecodedImage {
        width,
        height,
        rgba,
    })
}
