//! Pure-Rust GGUF BPE tokenizer (`gpt2` / `qwen2` byte-level BPE parsed directly from GGUF metadata).

use std::collections::HashMap;

use anyhow::{Context, Result};

use crate::gguf_tensors::GgufTensorIndex;

fn gpt2_bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut enc = [' '; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap_or(' ');
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

pub struct GgufBpeTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_ch: [char; 256],
    ch_to_byte: HashMap<char, u8>,
    pub bos_token_id: u32,
    pub add_bos_token: bool,
    pub eos_token_id: u32,
}

impl GgufBpeTokenizer {
    pub fn from_gguf(idx: &GgufTensorIndex) -> Result<Self> {
        let vocab = idx
            .meta_str_vec("tokenizer.ggml.tokens")
            .context("GGUF missing tokenizer.ggml.tokens")?
            .to_vec();
        let merges = idx
            .meta_str_vec("tokenizer.ggml.merges")
            .map(|m| m.to_vec())
            .unwrap_or_default();
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }
        let (byte_to_ch, ch_to_byte) = gpt2_bytes_to_unicode();
        let bos_token_id = idx
            .meta_u32("tokenizer.ggml.bos_token_id")
            .or_else(|| token_to_id.get("<s>").copied())
            .unwrap_or(1);
        let add_bos_token = idx
            .meta_u32("tokenizer.ggml.add_bos_token")
            .map(|v| v != 0)
            .unwrap_or(false);
        let eos_token_id = idx
            .meta_u32("tokenizer.ggml.eos_token_id")
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .unwrap_or(151645);
        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            byte_to_ch,
            ch_to_byte,
            bos_token_id,
            add_bos_token,
            eos_token_id,
        })
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_ch[b as usize].to_string())
            .collect();
        while syms.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(syms[i].clone(), syms[i + 1].clone()))
                    && best.is_none_or(|(_, br)| rank < br)
                {
                    best = Some((i, rank));
                }
            }
            let Some((pos, _)) = best else {
                break;
            };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            syms[pos] = merged;
            syms.remove(pos + 1);
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    /// Encode text cleanly preserving `<|im_start|>` / `<|im_end|>` special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|vision_pad|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<think>",
            "</think>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
            "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]",
            "[TOOL_CALLS]",
            "[ARGS]",
            "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]",
            "[TOOL_CONTENT]",
            "[MODEL_SETTINGS]",
            "[/MODEL_SETTINGS]",
            "[THINK]",
            "[/THINK]",
            "[IMG]",
            "[IMG_BREAK]",
            "[IMG_END]",
        ];
        let mut rest = text;
        while !rest.is_empty() {
            let next_sp = specials
                .iter()
                .filter(|&&sp| self.token_to_id.contains_key(sp))
                .filter_map(|&sp| rest.find(sp).map(|pos| (pos, sp)))
                .min_by_key(|(pos, _)| *pos);
            let Some((pos, sp)) = next_sp else {
                self.encode_chunks(rest, &mut out);
                break;
            };
            if pos > 0 {
                self.encode_chunks(&rest[..pos], &mut out);
            }
            if let Some(&id) = self.token_to_id.get(sp) {
                out.push(id);
            }
            rest = &rest[pos + sp.len()..];
        }
        out
    }

    /// Encode text prepending `bos_token_id` when `add_bos_token` is set in GGUF metadata.
    pub fn encode_with_bos(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode(text);
        if self.add_bos_token && ids.first().copied() != Some(self.bos_token_id) {
            ids.insert(0, self.bos_token_id);
        }
        ids
    }

    fn encode_chunks(&self, text: &str, out: &mut Vec<u32>) {
        // Split at space/newline boundaries keeping leading spaces attached cleanly (GPT-2/Qwen rule).
        let mut start = 0usize;
        let bytes = text.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if i > start && (b == b' ' || b == b'\n') {
                self.bpe_encode_piece(&text[start..i], out);
                start = i;
            }
        }
        if start < text.len() {
            self.bpe_encode_piece(&text[start..], out);
        }
    }

    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if id == self.eos_token_id || tok == "<|im_end|>" || tok == "<|endoftext|>" || tok == "</s>" {
                break;
            }
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || matches!(
                    tok.as_str(),
                    "<s>" | "<unk>" | "<pad>" | "[INST]" | "[/INST]" | "[SYSTEM_PROMPT]"
                        | "[/SYSTEM_PROMPT]" | "[MODEL_SETTINGS]" | "[/MODEL_SETTINGS]"
                        | "[AVAILABLE_TOOLS]" | "[/AVAILABLE_TOOLS]" | "[TOOL_RESULTS]"
                        | "[/TOOL_RESULTS]" | "[TOOL_CONTENT]"
                )
            {
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.ch_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
