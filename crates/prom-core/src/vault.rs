//! E2EE zero-knowledge `GINVLT01` vault (`scrypt` + `gzip` + `AES-256-GCM`),
//! Linux `keyctl` `@u` passphrase caching, additive union merge, and remote sync.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use hmac::{Hmac, Mac};
use rand::RngCore;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::memory::{open_memory_db, open_notes_db, sha256_hex};
use crate::remote_catalog::resolve_env_or_dotenv;
use crate::sessions::unix_now_secs;

pub const VAULT_MAGIC: &[u8; 8] = b"GINVLT01";
pub const SCRYPT_N: usize = 32_768;
pub const SCRYPT_R: usize = 8;
pub const SCRYPT_P: usize = 1;

type HmacSha256 = Hmac<Sha256>;

// --------------------------------------------------------------------------- RFC 7914 Scrypt

fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], rounds: u32, out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut block_idx: u32 = 1;
    while out.len() < out_len {
        let mut mac = <HmacSha256 as Mac>::new_from_slice(password).expect("HMAC key");
        mac.update(salt);
        mac.update(&block_idx.to_be_bytes());
        let mut u = mac.finalize().into_bytes();
        let mut t = u;
        for _ in 1..rounds {
            let mut m = <HmacSha256 as Mac>::new_from_slice(password).expect("HMAC key");
            m.update(&u);
            u = m.finalize().into_bytes();
            for (ti, ui) in t.iter_mut().zip(u.iter()) {
                *ti ^= *ui;
            }
        }
        let take = (out_len - out.len()).min(t.len());
        out.extend_from_slice(&t[..take]);
        block_idx = block_idx.wrapping_add(1);
    }
    out
}

#[inline]
fn quarter_round(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    x[b] ^= x[a].wrapping_add(x[d]).rotate_left(7);
    x[c] ^= x[b].wrapping_add(x[a]).rotate_left(9);
    x[d] ^= x[c].wrapping_add(x[b]).rotate_left(13);
    x[a] ^= x[d].wrapping_add(x[c]).rotate_left(18);
}

#[inline]
fn salsa20_8(b: &mut [u32; 16]) {
    let mut x = *b;
    for _ in 0..4 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 5, 9, 13, 1);
        quarter_round(&mut x, 10, 14, 2, 6);
        quarter_round(&mut x, 15, 3, 7, 11);
        quarter_round(&mut x, 0, 1, 2, 3);
        quarter_round(&mut x, 5, 6, 7, 4);
        quarter_round(&mut x, 10, 11, 8, 9);
        quarter_round(&mut x, 15, 12, 13, 14);
    }
    for i in 0..16 {
        b[i] = b[i].wrapping_add(x[i]);
    }
}

fn scrypt_block_mix(b: &mut [u32], scratch: &mut [u32], r: usize) {
    let chunks = 2 * r;
    let mut x = [0u32; 16];
    x.copy_from_slice(&b[(chunks - 1) * 16..chunks * 16]);
    for i in 0..chunks {
        let src = &b[i * 16..(i + 1) * 16];
        for k in 0..16 {
            x[k] ^= src[k];
        }
        salsa20_8(&mut x);
        let dst_chunk = if i % 2 == 0 { i / 2 } else { r + (i / 2) };
        scratch[dst_chunk * 16..(dst_chunk + 1) * 16].copy_from_slice(&x);
    }
    b.copy_from_slice(scratch);
}

fn scrypt_romix(b: &mut [u32], r: usize, n: usize) {
    let words = 32 * r;
    let mut v: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut scratch = vec![0u32; words];
    let mut x = b.to_vec();
    for _ in 0..n {
        v.push(x.clone());
        scrypt_block_mix(&mut x, &mut scratch, r);
    }
    let last_offset = (2 * r - 1) * 16;
    let mask = n - 1;
    for _ in 0..n {
        let j = (x[last_offset] as usize) & mask;
        let vj = &v[j];
        for k in 0..words {
            x[k] ^= vj[k];
        }
        scrypt_block_mix(&mut x, &mut scratch, r);
    }
    b.copy_from_slice(&x);
}

fn volatile_zero_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned mutable reference to an owned byte.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// RFC 7914 scrypt key derivation.
pub fn scrypt_derive(
    password: &[u8],
    salt: &[u8],
    n: usize,
    r: usize,
    p: usize,
    dk_len: usize,
) -> Result<Vec<u8>> {
    if n < 2 || !n.is_power_of_two() || r == 0 || p == 0 {
        bail!("invalid scrypt parameters n={n} r={r} p={p}");
    }
    let block_bytes = 128 * r;
    let mut b_bytes = pbkdf2_hmac_sha256(password, salt, 1, p * block_bytes);
    let mut words = vec![0u32; 32 * r];
    for pi in 0..p {
        let slice = &mut b_bytes[pi * block_bytes..(pi + 1) * block_bytes];
        let (chunks, _) = slice.as_chunks::<4>();
        for (wi, chunk) in chunks.iter().enumerate() {
            words[wi] = u32::from_le_bytes(*chunk);
        }
        scrypt_romix(&mut words, r, n);
        for (wi, w) in words.iter().enumerate() {
            slice[wi * 4..(wi + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let out = pbkdf2_hmac_sha256(password, &b_bytes, 1, dk_len);
    volatile_zero_bytes(&mut b_bytes);
    for w in words.iter_mut() {
        // SAFETY: `w` is an owned u32 inside `words`.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    Ok(out)
}

fn derive_vault_keys(passphrase: &str, salt: &[u8], n: usize, r: usize, p: usize) -> Result<([u8; 32], [u8; 32])> {
    let mut dk = scrypt_derive(passphrase.as_bytes(), salt, n, r, p, 64)?;
    let mut enc = [0u8; 32];
    let mut mac = [0u8; 32];
    enc.copy_from_slice(&dk[..32]);
    mac.copy_from_slice(&dk[32..64]);
    volatile_zero_bytes(&mut dk);
    Ok((enc, mac))
}

// --------------------------------------------------------------------------- Gzip via system `/usr/bin/gzip`

fn gzip_compress(raw: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new("gzip")
        .args(["-6", "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn gzip")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(raw)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!("gzip compression failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(out.stdout)
}

fn gzip_decompress(gz: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new("gzip")
        .args(["-d", "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn gzip -d")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(gz)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!("gzip decompression failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(out.stdout)
}

// --------------------------------------------------------------------------- GINVLT01 Wire Format

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VaultHeader {
    alg: String,
    iv: String,
    kdf: String,
    n: usize,
    p: usize,
    r: usize,
    salt: String,
    #[serde(default)]
    tag: Option<String>,
    v: u32,
}

/// Encrypt plaintext bytes into the `GINVLT01` envelope (compatible with legacy `engine/vault.py`).
pub fn encrypt_vault_bytes(plaintext: &[u8], passphrase: &str) -> Result<Vec<u8>> {
    encrypt_vault_bytes_with_params(plaintext, passphrase, SCRYPT_N, SCRYPT_R, SCRYPT_P)
}

/// Encrypt plaintext bytes with explicit scrypt parameters (used by tests for fast N).
pub fn encrypt_vault_bytes_with_params(
    plaintext: &[u8],
    passphrase: &str,
    n: usize,
    r: usize,
    p: usize,
) -> Result<Vec<u8>> {
    if passphrase.trim().is_empty() {
        bail!("vault passphrase cannot be empty");
    }
    let mut salt = [0u8; 16];
    let mut iv = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut salt);
    rand::thread_rng().fill_bytes(&mut iv);
    let (enc_key, _) = derive_vault_keys(passphrase, &salt, n, r, p)?;
    let compressed = gzip_compress(plaintext)?;
    let mut aad = Vec::with_capacity(8 + 16 + 12);
    aad.extend_from_slice(VAULT_MAGIC);
    aad.extend_from_slice(&salt);
    aad.extend_from_slice(&iv);
    let cipher = Aes256Gcm::new_from_slice(&enc_key).context("AES-256-GCM key init")?;
    let ct = cipher
        .encrypt(
            Nonce::from_slice(&iv),
            Payload {
                msg: &compressed,
                aad: &aad,
            },
        )
        .map_err(|e| anyhow::anyhow!("AES-256-GCM encrypt failed: {e}"))?;

    // Keys sorted alphabetically matching Python `json.dumps(..., separators=(",", ":"), sort_keys=True)`
    let hdr_json = serde_json::json!({
        "alg": "aes-256-gcm",
        "iv": B64.encode(iv),
        "kdf": "scrypt",
        "n": n,
        "p": p,
        "r": r,
        "salt": B64.encode(salt),
        "v": 1,
    });
    let hdr_bytes = serde_json::to_vec(&hdr_json)?;
    let hdr_len = u32::try_from(hdr_bytes.len()).context("vault header too large")?;

    let mut blob = Vec::with_capacity(8 + 4 + hdr_bytes.len() + ct.len());
    blob.extend_from_slice(VAULT_MAGIC);
    blob.extend_from_slice(&hdr_len.to_be_bytes());
    blob.extend_from_slice(&hdr_bytes);
    blob.extend_from_slice(&ct);
    Ok(blob)
}

/// Decrypt a `GINVLT01` envelope (`aes-256-gcm` or legacy `openssl-aes256ctr-hmac`).
pub fn decrypt_vault_bytes(blob: &[u8], passphrase: &str) -> Result<Vec<u8>> {
    if blob.len() < 12 || &blob[..8] != VAULT_MAGIC {
        bail!("invalid vault header magic");
    }
    let hdr_len = u32::from_be_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
    let hdr_end = 12usize.saturating_add(hdr_len);
    if hdr_len == 0 || hdr_len > 65_536 || hdr_end > blob.len() {
        bail!("corrupted vault header length");
    }
    let hdr: VaultHeader =
        serde_json::from_slice(&blob[12..hdr_end]).context("malformed vault metadata")?;
    let salt = B64.decode(&hdr.salt).context("invalid base64 salt")?;
    let iv = B64.decode(&hdr.iv).context("invalid base64 iv")?;
    let n = if hdr.n == 0 { SCRYPT_N } else { hdr.n };
    let r = if hdr.r == 0 { SCRYPT_R } else { hdr.r };
    let p = if hdr.p == 0 { SCRYPT_P } else { hdr.p };
    if !n.is_power_of_two()
        || !(16..=(1 << 20)).contains(&n)
        || !(1..=64).contains(&r)
        || !(1..=16).contains(&p)
        || (n as u64).saturating_mul(r as u64) > (1 << 21)
    {
        bail!("unsafe or unsupported vault scrypt parameters (n={n}, r={r}, p={p})");
    }
    let ct = &blob[hdr_end..];
    let (enc_key, mac_key) = derive_vault_keys(passphrase, &salt, n, r, p)?;

    if hdr.alg == "aes-256-gcm" {
        if iv.len() != 12 {
            bail!("invalid GCM IV length {}", iv.len());
        }
        let mut aad = Vec::with_capacity(8 + salt.len() + iv.len());
        aad.extend_from_slice(VAULT_MAGIC);
        aad.extend_from_slice(&salt);
        aad.extend_from_slice(&iv);
        let cipher = Aes256Gcm::new_from_slice(&enc_key).context("AES-256-GCM init")?;
        let compressed = cipher
            .decrypt(
                Nonce::from_slice(&iv),
                Payload { msg: ct, aad: &aad },
            )
            .map_err(|_| anyhow::anyhow!("wrong passphrase or corrupted/tampered vault"))?;
        return gzip_decompress(&compressed);
    }

    if hdr.alg == "openssl-aes256ctr-hmac" {
        let expected_tag_b64 = hdr.tag.as_deref().context("missing MAC tag")?;
        let expected_mac = B64.decode(expected_tag_b64).context("invalid MAC tag")?;
        let mut mac = <HmacSha256 as Mac>::new_from_slice(&mac_key)?;
        mac.update(VAULT_MAGIC);
        mac.update(&salt);
        mac.update(&iv);
        mac.update(ct);
        if mac.verify_slice(&expected_mac).is_err() {
            bail!("wrong passphrase or corrupted/tampered vault");
        }
        let key_hex: String = enc_key.iter().map(|b| format!("{b:02x}")).collect();
        let iv_hex: String = iv.iter().map(|b| format!("{b:02x}")).collect();
        let mut child = Command::new("openssl")
            .args(["enc", "-d", "-aes-256-ctr", "-K", &key_hex, "-iv", &iv_hex, "-nosalt"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("openssl CLI missing for legacy vault decryption")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(ct)?;
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            bail!("openssl decryption failed");
        }
        return gzip_decompress(&out.stdout);
    }

    bail!("unsupported vault cipher algorithm: {}", hdr.alg)
}

// --------------------------------------------------------------------------- Linux `keyctl` @u Passphrase Cache

pub fn vault_scope_id(data_dir: &Path) -> String {
    let canon = std::fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let mut h = Sha256::new();
    h.update(canon.to_string_lossy().as_bytes());
    let hex = format!("{:x}", h.finalize());
    hex[..12].to_string()
}

pub fn keyctl_desc(data_dir: &Path) -> String {
    format!("gin_vault:{}", vault_scope_id(data_dir))
}

pub fn resolve_key_cache_mode(data_dir: &Path) -> String {
    if let Some(v) = resolve_env_or_dotenv(&["GIN_VAULT_KEY_CACHE"]) {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "boot" | "session" | "off") {
            return low;
        }
    }
    let set_p = data_dir.join("settings.json");
    if let Ok(raw) = std::fs::read_to_string(set_p)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(m) = val.get("vault_key_cache").and_then(|x| x.as_str())
    {
        let low = m.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "boot" | "session" | "off") {
            return low;
        }
    }
    "boot".to_string()
}

pub fn load_cached_passphrase(data_dir: &Path) -> Option<String> {
    if resolve_key_cache_mode(data_dir) != "boot" {
        return None;
    }
    let desc = keyctl_desc(data_dir);
    let req = Command::new("keyctl")
        .args(["request", "user", &desc, "@u"])
        .output()
        .ok()?;
    if !req.status.success() {
        return None;
    }
    let key_id = String::from_utf8_lossy(&req.stdout).trim().to_string();
    if key_id.is_empty() || !key_id.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let pipe = Command::new("keyctl").args(["pipe", &key_id]).output().ok()?;
    if !pipe.status.success() || pipe.stdout.is_empty() {
        return None;
    }
    String::from_utf8(pipe.stdout).ok().filter(|s| !s.is_empty())
}

pub fn cache_vault_passphrase(passphrase: &str, data_dir: &Path) -> bool {
    if passphrase.is_empty() || resolve_key_cache_mode(data_dir) != "boot" {
        return false;
    }
    let desc = keyctl_desc(data_dir);
    let Ok(mut child) = Command::new("keyctl")
        .args(["padd", "user", &desc, "@u"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(passphrase.as_bytes());
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

pub fn clear_cached_passphrase(data_dir: &Path) {
    let desc = keyctl_desc(data_dir);
    if let Ok(req) = Command::new("keyctl")
        .args(["request", "user", &desc, "@u"])
        .output()
        && req.status.success()
    {
        let key_id = String::from_utf8_lossy(&req.stdout).trim().to_string();
        if !key_id.is_empty() && key_id.chars().all(|c| c.is_ascii_digit()) {
            let _ = Command::new("keyctl")
                .args(["unlink", &key_id, "@u"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

// --------------------------------------------------------------------------- Vault Payload Export / Merge / Apply

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VaultMemoryRow {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub key_text: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VaultToolPatternRow {
    #[serde(default)]
    pub tool: String,
    #[serde(default)]
    pub outcome: String,
    #[serde(default)]
    pub signature: String,
    #[serde(default)]
    pub created_at: String,
    #[serde(default = "default_one")]
    pub count: i64,
}

fn default_one() -> i64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VaultNoteRow {
    #[serde(default)]
    pub slug: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VaultPayload {
    #[serde(default = "default_one_u32")]
    pub v: u32,
    #[serde(default)]
    pub exported_at: String,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub memories: Vec<VaultMemoryRow>,
    #[serde(default)]
    pub tool_patterns: Vec<VaultToolPatternRow>,
    #[serde(default)]
    pub notes_rows: Vec<VaultNoteRow>,
    #[serde(default)]
    pub note_files: BTreeMap<String, String>,
    #[serde(default)]
    pub sessions: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prom_sessions: BTreeMap<String, Value>,
    #[serde(default)]
    pub memory_md: String,
    #[serde(default)]
    pub settings: Value,
}

fn default_one_u32() -> u32 {
    1
}

#[derive(Debug, Clone, Default)]
pub struct VaultMergeStats {
    pub memories_added: usize,
    pub notes_added: usize,
    pub sessions_added: usize,
    pub conflicts_preserved: usize,
}

fn hostname_label() -> String {
    std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "localhost".into())
}

fn read_json_dir_map(dir: &Path) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json")
            && p.is_file()
            && let Some(name) = p.file_name().and_then(|n| n.to_str())
            && let Ok(raw) = std::fs::read_to_string(&p)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
        {
            out.insert(name.to_string(), val);
        }
    }
    out
}

pub fn export_vault_payload(data_dir: &Path, prom_sessions_dir: Option<&Path>) -> VaultPayload {
    let mut payload = VaultPayload {
        v: 1,
        exported_at: format!("{}", unix_now_secs()),
        device: hostname_label(),
        ..Default::default()
    };

    let mem_db = data_dir.join("memory.db");
    if mem_db.is_file()
        && let Ok(conn) = Connection::open(&mem_db)
    {
        let _ = conn.busy_timeout(std::time::Duration::from_secs(10));
        if let Ok(mut st) = conn.prepare(
            "SELECT kind, scope, key_text, content, content_hash, updated_at FROM memories",
        ) && let Ok(rows) = st.query_map([], |r| {
            Ok(VaultMemoryRow {
                kind: r.get::<_, Option<String>>(0)?.unwrap_or_default(),
                scope: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                key_text: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                content: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                content_hash: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                updated_at: r.get::<_, Option<String>>(5)?.unwrap_or_default(),
            })
        }) {
            payload.memories = rows.flatten().collect();
        }
        if let Ok(mut st) = conn.prepare(
            "SELECT tool, outcome, COALESCE(signature,''), COALESCE(created_at,''), COALESCE(count,1) FROM tool_patterns",
        ) && let Ok(rows) = st.query_map([], |r| {
            Ok(VaultToolPatternRow {
                tool: r.get(0)?,
                outcome: r.get(1)?,
                signature: r.get(2)?,
                created_at: r.get(3)?,
                count: r.get(4)?,
            })
        }) {
            payload.tool_patterns = rows.flatten().collect();
        }
    }

    let notes_db = data_dir.join("notes.db");
    if notes_db.is_file()
        && let Ok(conn) = Connection::open(&notes_db)
        && {
            let _ = conn.busy_timeout(std::time::Duration::from_secs(10));
            true
        }
        && let Ok(mut st) = conn.prepare("SELECT slug, title, path, body, updated_at FROM notes")
        && let Ok(rows) = st.query_map([], |r| {
            Ok(VaultNoteRow {
                slug: r.get::<_, Option<String>>(0)?.unwrap_or_default(),
                title: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                path: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                body: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                updated_at: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
            })
        })
    {
        payload.notes_rows = rows.flatten().collect();
    }

    let notes_dir = data_dir.join("notes");
    if let Ok(rd) = std::fs::read_dir(&notes_dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("md")
                && p.is_file()
                && let Some(name) = p.file_name().and_then(|n| n.to_str())
                && let Ok(txt) = std::fs::read_to_string(&p)
            {
                payload.note_files.insert(name.to_string(), txt);
            }
        }
    }

    payload.sessions = read_json_dir_map(&data_dir.join("sessions"));
    if let Some(p_sess) = prom_sessions_dir {
        payload.prom_sessions = read_json_dir_map(p_sess);
    }
    if let Ok(txt) = std::fs::read_to_string(data_dir.join("memory.md")) {
        payload.memory_md = txt;
    }
    if let Ok(raw) = std::fs::read_to_string(data_dir.join("settings.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&raw)
        && v.is_object()
    {
        payload.settings = v;
    }
    payload
}

fn short_hash(text: &str) -> String {
    sha256_hex(text.as_bytes())[..8].to_string()
}

fn merge_text_lines(local_txt: &str, remote_txt: &str) -> String {
    if remote_txt.trim().is_empty() {
        return local_txt.to_string();
    }
    if local_txt.trim().is_empty() {
        return remote_txt.to_string();
    }
    if remote_txt.trim() == local_txt.trim() {
        return local_txt.to_string();
    }
    let local_lines: HashSet<&str> = local_txt.lines().collect();
    let extras: Vec<&str> = remote_txt
        .lines()
        .filter(|ln| !ln.trim().is_empty() && !local_lines.contains(ln))
        .collect();
    if extras.is_empty() {
        return local_txt.to_string();
    }
    let sep = if local_txt.ends_with('\n') { "\n" } else { "\n\n" };
    format!("{local_txt}{sep}{}\n", extras.join("\n"))
}

fn merge_session_maps(
    local_s: &BTreeMap<String, Value>,
    remote_s: &BTreeMap<String, Value>,
    stats: &mut VaultMergeStats,
) -> BTreeMap<String, Value> {
    let mut merged = local_s.clone();
    for (fname, obj) in remote_s {
        if let Some(existing) = merged.get(fname) {
            if serde_json::to_string(existing).ok() != serde_json::to_string(obj).ok() {
                let c_name = if let Some(stem) = fname.strip_suffix(".json") {
                    let h = short_hash(&serde_json::to_string(obj).unwrap_or_default());
                    format!("{stem}.remote-{h}.json")
                } else {
                    format!("{fname}.remote")
                };
                merged.entry(c_name).or_insert_with(|| {
                    stats.conflicts_preserved += 1;
                    obj.clone()
                });
            }
        } else {
            merged.insert(fname.clone(), obj.clone());
            stats.sessions_added += 1;
        }
    }
    merged
}

/// Additive, non-destructive union merge across local and remote vault snapshots.
pub fn merge_vault_payloads(
    local_p: &VaultPayload,
    remote_p: &VaultPayload,
) -> (VaultPayload, VaultMergeStats) {
    let mut stats = VaultMergeStats::default();

    // 1. Memories by content_hash
    let mut mem_map: BTreeMap<String, VaultMemoryRow> = BTreeMap::new();
    for row in &local_p.memories {
        let h = if row.content_hash.is_empty() {
            sha256_hex(row.content.as_bytes())
        } else {
            row.content_hash.clone()
        };
        let mut cloned = row.clone();
        cloned.content_hash = h.clone();
        mem_map.insert(h, cloned);
    }
    for row in &remote_p.memories {
        let h = if row.content_hash.is_empty() {
            sha256_hex(row.content.as_bytes())
        } else {
            row.content_hash.clone()
        };
        if let Some(existing) = mem_map.get_mut(&h) {
            if row.updated_at > existing.updated_at {
                existing.updated_at = row.updated_at.clone();
            }
        } else {
            let mut cloned = row.clone();
            cloned.content_hash = h.clone();
            mem_map.insert(h, cloned);
            stats.memories_added += 1;
        }
    }

    // 2. Tool patterns (keep max count)
    let mut pat_map: BTreeMap<(String, String, String), VaultToolPatternRow> = BTreeMap::new();
    for p in local_p.tool_patterns.iter().chain(&remote_p.tool_patterns) {
        if p.tool.is_empty() {
            continue;
        }
        let k = (p.tool.clone(), p.outcome.clone(), p.signature.clone());
        match pat_map.get_mut(&k) {
            Some(ex) => {
                if p.count > ex.count {
                    ex.count = p.count;
                }
            }
            None => {
                pat_map.insert(k, p.clone());
            }
        }
    }

    // 3. Notes DB rows by slug (preserve conflicting edits under unique slug)
    let mut notes_map: BTreeMap<String, VaultNoteRow> = BTreeMap::new();
    for nr in &local_p.notes_rows {
        if !nr.slug.trim().is_empty() {
            notes_map.insert(nr.slug.clone(), nr.clone());
        }
    }
    for nr in &remote_p.notes_rows {
        if nr.slug.trim().is_empty() {
            continue;
        }
        if let Some(ex) = notes_map.get(&nr.slug) {
            if ex.body != nr.body {
                let c_slug = format!("{}-remote-{}", nr.slug, short_hash(&nr.body));
                notes_map.entry(c_slug.clone()).or_insert_with(|| {
                    let mut c_row = nr.clone();
                    c_row.slug = c_slug;
                    stats.conflicts_preserved += 1;
                    c_row
                });
            }
        } else {
            notes_map.insert(nr.slug.clone(), nr.clone());
            stats.notes_added += 1;
        }
    }

    // 4. Markdown note files
    let mut files_map = local_p.note_files.clone();
    for (fname, txt) in &remote_p.note_files {
        if let Some(ex) = files_map.get(fname) {
            if ex.trim() != txt.trim() {
                let c_name = if let Some(stem) = fname.strip_suffix(".md") {
                    format!("{stem}.remote-{}.md", short_hash(txt))
                } else {
                    format!("{fname}.remote-{}", short_hash(txt))
                };
                files_map.entry(c_name).or_insert_with(|| {
                    stats.conflicts_preserved += 1;
                    txt.clone()
                });
            }
        } else {
            files_map.insert(fname.clone(), txt.clone());
            stats.notes_added += 1;
        }
    }

    // 5. Sessions (both gintools & prom)
    let sess_map = merge_session_maps(&local_p.sessions, &remote_p.sessions, &mut stats);
    let prom_sess_map =
        merge_session_maps(&local_p.prom_sessions, &remote_p.prom_sessions, &mut stats);

    // 6. memory.md
    let merged_md = merge_text_lines(&local_p.memory_md, &remote_p.memory_md);

    // 7. Settings (union missing keys)
    let mut merged_settings = match &local_p.settings {
        Value::Object(m) => m.clone(),
        _ => serde_json::Map::new(),
    };
    if let Value::Object(rm) = &remote_p.settings {
        for (k, v) in rm {
            merged_settings.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }

    let out = VaultPayload {
        v: 1,
        exported_at: format!("{}", unix_now_secs()),
        device: hostname_label(),
        memories: mem_map.into_values().collect(),
        tool_patterns: pat_map.into_values().collect(),
        notes_rows: notes_map.into_values().collect(),
        note_files: files_map,
        sessions: sess_map,
        prom_sessions: prom_sess_map,
        memory_md: merged_md,
        settings: Value::Object(merged_settings),
    };
    (out, stats)
}

fn write_pre_sync_backup(data_dir: &Path, prom_sessions_dir: Option<&Path>) -> Option<PathBuf> {
    let bak_dir = data_dir.join("backups");
    std::fs::create_dir_all(&bak_dir).ok()?;
    let snap = export_vault_payload(data_dir, prom_sessions_dir);
    let json_bytes = serde_json::to_vec(&snap).ok()?;
    let gz_bytes = gzip_compress(&json_bytes).ok()?;
    let p = bak_dir.join(format!("pre_sync_{}.json.gz", unix_now_secs()));
    atomic_write_0600(&p, &gz_bytes).ok()?;
    if let Ok(rd) = std::fs::read_dir(&bak_dir) {
        let mut old: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|x| {
                x.file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| s.starts_with("pre_sync_") && s.ends_with(".json.gz"))
                    .unwrap_or(false)
            })
            .collect();
        old.sort();
        if old.len() > 5 {
            for rm in &old[..old.len() - 5] {
                let _ = std::fs::remove_file(rm);
            }
        }
    }
    Some(p)
}

fn safe_basename(name: &str) -> Option<&str> {
    Path::new(name).file_name().and_then(|n| n.to_str()).filter(|s| !s.is_empty())
}

pub fn apply_vault_payload(
    payload: &VaultPayload,
    data_dir: &Path,
    prom_sessions_dir: Option<&Path>,
) -> Result<Option<PathBuf>> {
    std::fs::create_dir_all(data_dir)?;
    let backup = write_pre_sync_backup(data_dir, prom_sessions_dir);

    let mem_db = data_dir.join("memory.db");
    if !payload.memories.is_empty() || !payload.tool_patterns.is_empty() || mem_db.exists() {
        let conn = open_memory_db(&mem_db)?;
        for row in &payload.memories {
            if row.content.trim().is_empty() {
                continue;
            }
            let chash = if row.content_hash.is_empty() {
                sha256_hex(row.content.as_bytes())
            } else {
                row.content_hash.clone()
            };
            let kind = if row.kind.is_empty() { "fact" } else { &row.kind };
            let scope = if row.scope.is_empty() { "global" } else { &row.scope };
            let updated = if row.updated_at.is_empty() {
                "1970-01-01 00:00:00"
            } else {
                &row.updated_at
            };
            conn.execute(
                r#"
                INSERT INTO memories(kind, scope, key_text, content, content_hash, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(content_hash) DO UPDATE SET
                    updated_at = MAX(memories.updated_at, excluded.updated_at)
                "#,
                params![kind, scope, &row.key_text, &row.content, chash, updated],
            )?;
        }

        let mut existing_pats: HashMap<(String, String, String), i64> = HashMap::new();
        if let Ok(mut st) = conn.prepare("SELECT tool, outcome, COALESCE(signature,''), COALESCE(count,1) FROM tool_patterns")
            && let Ok(rows) = st.query_map([], |r| {
                Ok(((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?), r.get::<_, i64>(3)?))
            })
        {
            for (k, cnt) in rows.flatten() {
                existing_pats.insert(k, cnt);
            }
        }
        for pat in &payload.tool_patterns {
            if pat.tool.is_empty() {
                continue;
            }
            let k = (pat.tool.clone(), pat.outcome.clone(), pat.signature.clone());
            match existing_pats.get(&k) {
                None => {
                    conn.execute(
                        "INSERT INTO tool_patterns(tool, outcome, signature, created_at, count) VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![k.0, k.1, k.2, pat.created_at, pat.count.max(1)],
                    )?;
                }
                Some(&prev) if pat.count > prev => {
                    conn.execute(
                        "UPDATE tool_patterns SET count = ?1 WHERE tool = ?2 AND outcome = ?3 AND signature = ?4",
                        params![pat.count, k.0, k.1, k.2],
                    )?;
                }
                _ => {}
            }
        }
    }

    let notes_db = data_dir.join("notes.db");
    if !payload.notes_rows.is_empty() || notes_db.exists() {
        let n_conn = open_notes_db(&notes_db)?;
        for nr in &payload.notes_rows {
            let slug = nr.slug.trim();
            if slug.is_empty() {
                continue;
            }
            let title = if nr.title.is_empty() { slug } else { &nr.title };
            let default_p = data_dir.join("notes").join(format!("{slug}.md"));
            let path_s = if nr.path.is_empty() {
                default_p.to_string_lossy().to_string()
            } else {
                nr.path.clone()
            };
            let updated = if nr.updated_at.is_empty() {
                "1970-01-01 00:00:00"
            } else {
                &nr.updated_at
            };
            n_conn.execute(
                r#"
                INSERT INTO notes(slug, title, path, body, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5)
                ON CONFLICT(slug) DO UPDATE SET
                    title = excluded.title,
                    path = excluded.path,
                    body = excluded.body,
                    updated_at = MAX(notes.updated_at, excluded.updated_at)
                "#,
                params![slug, title, path_s, &nr.body, updated],
            )?;
        }
    }

    if !payload.note_files.is_empty() {
        let ndir = data_dir.join("notes");
        std::fs::create_dir_all(&ndir)?;
        for (fname, txt) in &payload.note_files {
            if let Some(safe) = safe_basename(fname) {
                atomic_write_0600(&ndir.join(safe), txt.as_bytes())?;
            }
        }
    }
    if !payload.sessions.is_empty() {
        let sdir = data_dir.join("sessions");
        std::fs::create_dir_all(&sdir)?;
        for (fname, obj) in &payload.sessions {
            if let Some(safe) = safe_basename(fname) {
                atomic_write_0600(&sdir.join(safe), serde_json::to_string_pretty(obj)?.as_bytes())?;
            }
        }
    }
    if !payload.prom_sessions.is_empty()
        && let Some(p_sdir) = prom_sessions_dir
    {
        std::fs::create_dir_all(p_sdir)?;
        for (fname, obj) in &payload.prom_sessions {
            if let Some(safe) = safe_basename(fname) {
                atomic_write_0600(&p_sdir.join(safe), serde_json::to_string_pretty(obj)?.as_bytes())?;
            }
        }
    }
    if !payload.memory_md.is_empty() {
        atomic_write_0600(&data_dir.join("memory.md"), payload.memory_md.as_bytes())?;
    }
    if payload.settings.is_object() {
        let sp = data_dir.join("settings.json");
        if !sp.is_file() {
            atomic_write_0600(&sp, serde_json::to_string_pretty(&payload.settings)?.as_bytes())?;
        }
    }
    Ok(backup)
}

fn atomic_write_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    crate::system::atomic_write_bytes_with_mode(path, bytes, Some(0o600))
}

pub fn seal_local_vault(
    data_dir: &Path,
    passphrase: &str,
    prom_sessions_dir: Option<&Path>,
) -> Result<(PathBuf, usize, usize)> {
    let vault_path = data_dir.join("vault.enc");
    let local_p = export_vault_payload(data_dir, prom_sessions_dir);
    let mem_cnt = local_p.memories.len();
    let raw = serde_json::to_vec(&local_p)?;
    let enc = encrypt_vault_bytes(&raw, passphrase)?;
    let enc_len = enc.len();
    atomic_write_0600(&vault_path, &enc)?;
    cache_vault_passphrase(passphrase, data_dir);
    Ok((vault_path, mem_cnt, enc_len))
}

pub fn unlock_local_vault(
    data_dir: &Path,
    passphrase: &str,
    prom_sessions_dir: Option<&Path>,
) -> Result<(usize, usize)> {
    let vault_path = data_dir.join("vault.enc");
    if !vault_path.is_file() {
        bail!("vault.enc does not exist at {}", vault_path.display());
    }
    let blob = std::fs::read(&vault_path)?;
    let raw = decrypt_vault_bytes(&blob, passphrase)?;
    let payload: VaultPayload = serde_json::from_slice(&raw)?;
    let mem_cnt = payload.memories.len();
    let note_cnt = payload.notes_rows.len();
    apply_vault_payload(&payload, data_dir, prom_sessions_dir)?;
    cache_vault_passphrase(passphrase, data_dir);
    Ok((mem_cnt, note_cnt))
}

// --------------------------------------------------------------------------- Remote Sync

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaultRemote {
    Dir(PathBuf),
    Git { repo_url: String },
    Sftp { spec: String },
}

pub fn resolve_vault_remote(data_dir: &Path) -> Option<String> {
    if let Some(v) = resolve_env_or_dotenv(&["GIN_VAULT_REMOTE"]) {
        let t = v.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    let sp = data_dir.join("settings.json");
    if let Ok(raw) = std::fs::read_to_string(sp)
        && let Ok(v) = serde_json::from_str::<Value>(&raw)
        && let Some(r) = v.get("vault_remote").and_then(|x| x.as_str())
    {
        let t = r.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

pub fn parse_vault_remote(remote_url: &str) -> Result<VaultRemote> {
    let url = remote_url.trim();
    if let Some(rest) = url.strip_prefix("dir:") {
        return Ok(VaultRemote::Dir(PathBuf::from(rest)));
    }
    if let Some(rest) = url.strip_prefix("git:") {
        return Ok(VaultRemote::Git {
            repo_url: rest.to_string(),
        });
    }
    if url.starts_with("sftp:") || url.contains("@") && url.contains(':') && !url.contains("://") {
        return Ok(VaultRemote::Sftp {
            spec: url.trim_start_matches("sftp:").to_string(),
        });
    }
    if url.starts_with("https://") || url.starts_with("ssh://") || url.ends_with(".git") {
        return Ok(VaultRemote::Git {
            repo_url: url.to_string(),
        });
    }
    let p = PathBuf::from(url);
    if p.exists() || url.starts_with('/') || url.starts_with('~') {
        return Ok(VaultRemote::Dir(p));
    }
    bail!("unsupported vault remote format: {url}")
}

#[derive(Debug, Clone)]
pub struct VaultSyncResult {
    pub stats: VaultMergeStats,
    pub pushed: bool,
    pub vault_bytes: usize,
    pub detail: String,
}

fn ensure_git_remote_dir(repo_url: &str, data_dir: &Path) -> Result<PathBuf> {
    let sync_dir = data_dir.join("vault_remote_git");
    if sync_dir.join(".git").is_dir() {
        let _ = Command::new("git")
            .args(["pull", "--rebase", "--autostash"])
            .current_dir(&sync_dir)
            .output();
        return Ok(sync_dir);
    }
    let out = Command::new("git")
        .args(["clone", "--depth", "1", repo_url, &sync_dir.to_string_lossy()])
        .output()?;
    if !out.status.success() {
        bail!("git clone failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(sync_dir)
}

fn read_remote_blob(remote: &VaultRemote, data_dir: &Path) -> Result<(Option<Vec<u8>>, Option<PathBuf>)> {
    match remote {
        VaultRemote::Dir(dir) => {
            std::fs::create_dir_all(dir)?;
            let target = dir.join("vault.enc");
            if target.is_file() {
                Ok((Some(std::fs::read(&target)?), Some(target)))
            } else {
                Ok((None, Some(target)))
            }
        }
        VaultRemote::Git { repo_url } => {
            let sync_dir = ensure_git_remote_dir(repo_url, data_dir)?;
            let target = sync_dir.join("vault.enc");
            if target.is_file() {
                Ok((Some(std::fs::read(&target)?), Some(sync_dir)))
            } else {
                Ok((None, Some(sync_dir)))
            }
        }
        VaultRemote::Sftp { spec } => {
            let tmp = data_dir.join("vault.sftp.tmp.enc");
            let st = Command::new("scp")
                .args(["-q", spec, &tmp.to_string_lossy()])
                .status();
            let blob = match st {
                Ok(s) if s.success() && tmp.is_file() => Some(std::fs::read(&tmp)?),
                _ => None,
            };
            let _ = std::fs::remove_file(&tmp);
            Ok((blob, None))
        }
    }
}

fn push_remote_blob(
    remote: &VaultRemote,
    work_dir: Option<&Path>,
    enc_blob: &[u8],
    data_dir: &Path,
) -> Result<String> {
    match remote {
        VaultRemote::Dir(dir) => {
            let target = dir.join("vault.enc");
            atomic_write_0600(&target, enc_blob)?;
            Ok(format!("synced dir: {}", target.display()))
        }
        VaultRemote::Git { .. } => {
            let sync_dir = work_dir.context("missing git sync directory")?;
            let target = sync_dir.join("vault.enc");
            atomic_write_0600(&target, enc_blob)?;
            let add = Command::new("git")
                .args(["add", "vault.enc"])
                .current_dir(sync_dir)
                .output()?;
            if !add.status.success() {
                bail!("git add failed: {}", String::from_utf8_lossy(&add.stderr));
            }
            let diff = Command::new("git")
                .args(["diff", "--cached", "--quiet", "--", "vault.enc"])
                .current_dir(sync_dir)
                .status()?;
            if diff.success() {
                return Ok("remote vault already up to date".to_string());
            }
            let msg = format!("vault sync {} ({})", hostname_label(), unix_now_secs());
            let commit = Command::new("git")
                .args(["commit", "-m", &msg])
                .current_dir(sync_dir)
                .output()?;
            if !commit.status.success() {
                bail!("git commit failed: {}", String::from_utf8_lossy(&commit.stderr));
            }
            let push = Command::new("git")
                .args(["push"])
                .current_dir(sync_dir)
                .output()?;
            if !push.status.success() {
                bail!("git push failed: {}", String::from_utf8_lossy(&push.stderr).trim());
            }
            Ok(format!("pushed encrypted vault ({} KiB)", enc_blob.len() / 1024))
        }
        VaultRemote::Sftp { spec } => {
            let tmp = data_dir.join("vault.sftp.push.enc");
            atomic_write_0600(&tmp, enc_blob)?;
            let out = Command::new("scp")
                .args(["-q", &tmp.to_string_lossy(), spec])
                .output()?;
            let _ = std::fs::remove_file(&tmp);
            if !out.status.success() {
                bail!("scp upload failed: {}", String::from_utf8_lossy(&out.stderr));
            }
            Ok(format!("pushed sftp ({} KiB)", enc_blob.len() / 1024))
        }
    }
}

/// Zero-knowledge encrypted pull -> union merge -> re-encrypt -> push.
pub fn sync_remote_vault(
    remote_url: &str,
    passphrase: &str,
    data_dir: &Path,
    prom_sessions_dir: Option<&Path>,
) -> Result<VaultSyncResult> {
    if passphrase.trim().is_empty() {
        bail!("vault passphrase required for sync");
    }
    let remote = parse_vault_remote(remote_url)?;
    let local_p = export_vault_payload(data_dir, prom_sessions_dir);
    let (remote_blob_opt, work_dir) = read_remote_blob(&remote, data_dir)?;

    let (merged, stats) = if let Some(r_blob) = remote_blob_opt {
        let raw = decrypt_vault_bytes(&r_blob, passphrase)?;
        let remote_p: VaultPayload = serde_json::from_slice(&raw)?;
        let (m, st) = merge_vault_payloads(&local_p, &remote_p);
        apply_vault_payload(&m, data_dir, prom_sessions_dir)?;
        (m, st)
    } else {
        (local_p, VaultMergeStats::default())
    };

    let merged_bytes = serde_json::to_vec(&merged)?;
    let enc_blob = encrypt_vault_bytes(&merged_bytes, passphrase)?;
    atomic_write_0600(&data_dir.join("vault.enc"), &enc_blob)?;
    cache_vault_passphrase(passphrase, data_dir);

    let detail = push_remote_blob(&remote, work_dir.as_deref(), &enc_blob, data_dir)?;
    Ok(VaultSyncResult {
        stats,
        pushed: true,
        vault_bytes: enc_blob.len(),
        detail,
    })
}

pub fn default_vault_status_summary(data_dir: &Path) -> String {
    let enc = data_dir.join("vault.enc");
    let sync_dir = data_dir.join("vault_remote_git");
    let remote = resolve_vault_remote(data_dir).unwrap_or_else(|| "none".into());
    let key_cached = load_cached_passphrase(data_dir).is_some();
    let sz_kib = enc.metadata().map(|m| m.len() / 1024).unwrap_or(0);
    format!(
        "Vault: {} ({} KiB, present={}) | unlocked(keyctl)={} | remote={} | git_cache={}",
        enc.display(),
        sz_kib,
        enc.is_file(),
        key_cached,
        remote,
        sync_dir.is_dir()
    )
}
