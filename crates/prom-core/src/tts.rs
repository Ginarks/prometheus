//! Unified local Text-to-Speech (`speak`) engine ported from legacy Python `native_speak`.
//!
//! Waterfall order:
//! 1. `kokoro-tts` (`~/.local/share/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}`) + `pw-play`/`paplay`/`aplay`/`ffplay`
//! 2. `piper` (`~/.local/share/piper-voices/{fr_FR-siwis-medium,en_US-lessac-medium}.onnx`) + audio player
//! 3. `spd-say`
//! 4. `termux-tts-speak`
//! 5. `espeak-ng` / `espeak`

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

pub const MAX_SPEAK_CHARS: usize = 2500;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpeakReport {
    pub backend: String,
    pub voice: String,
    pub lang: String,
    pub chars: usize,
    pub truncated: bool,
}

const FR_STOPWORDS: &[&str] = &[
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "est", "sont", "en", "dans",
    "pour", "sur", "avec", "qui", "que", "quoi", "dont", "ou", "mais", "donc", "or", "ni", "car",
    "pas", "plus", "ne", "se", "ce", "ces", "cet", "cette", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "nous", "vous", "ils", "elles", "je", "tu", "il", "elle", "on", "au",
    "aux", "par", "vers", "chez", "comme", "tout", "tous", "fait", "faire", "etre", "avoir",
    "bonjour", "salut", "merci",
];

const EN_STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "into", "what", "how", "why", "when",
    "where", "which", "have", "has", "had", "are", "was", "were", "can", "could", "should",
    "would", "make", "write", "edit", "read", "file", "files", "code", "use", "using", "just",
    "is", "it", "to", "of", "in", "on", "at", "by", "an", "as", "be", "or", "not", "your",
    "you", "we", "they", "he", "she", "hello", "thanks", "test", "open", "switch", "window",
];

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn which_bin(names: &[&str], extra_paths: &[PathBuf]) -> Option<PathBuf> {
    for p in extra_paths {
        if p.is_file() {
            return Some(p.clone());
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Detect French vs English speech language from diacritics, contractions, and stopwords.
pub fn detect_speech_lang(text: &str) -> &'static str {
    let low = text.to_lowercase();
    let has_fr_accents = low
        .chars()
        .any(|c| "àâçéèêëîïôùûüÿœæ".contains(c));
    let mut fr_score = if has_fr_accents { 3 } else { 0 };
    let mut en_score = 0;
    for raw_tok in low.split(|c: char| !c.is_alphabetic() && c != '\'') {
        if raw_tok.is_empty() {
            continue;
        }
        if ["l'", "d'", "j'", "n'", "m'", "t'", "s'", "c'", "qu'"]
            .iter()
            .any(|p| raw_tok.starts_with(p))
        {
            fr_score += 2;
        }
        let clean = raw_tok.trim_matches('\'');
        if FR_STOPWORDS.contains(&clean) {
            fr_score += 2;
        }
        if EN_STOPWORDS.contains(&clean) {
            en_score += 2;
        }
    }
    if fr_score > en_score { "fr" } else { "en" }
}

fn map_voice_alias(hint: &str) -> Option<String> {
    let k = hint.trim().to_ascii_lowercase();
    let mapped = match k.as_str() {
        "female" | "kore" | "af_kore" | "en" | "english" => "af_kore",
        "male" | "onyx" | "am_onyx" => "am_onyx",
        "fr" | "french" | "siwis" | "ff_siwis" => "ff_siwis",
        "" | "auto" | "default" => return None,
        other => other,
    };
    Some(mapped.to_string())
}

/// Parse optional `"female: ..."` / `"fr: ..."` prefix and apply optional `voice_override`.
pub fn parse_speak_input(raw: &str, voice_override: Option<&str>) -> (Option<String>, String) {
    let trimmed = raw.trim();
    let (prefix_voice, body) = if let Some((head, tail)) = trimmed.split_once(':') {
        let h = head.trim().to_ascii_lowercase();
        if matches!(
            h.as_str(),
            "female"
                | "male"
                | "kore"
                | "onyx"
                | "af_kore"
                | "am_onyx"
                | "fr"
                | "french"
                | "en"
                | "english"
                | "siwis"
                | "ff_siwis"
        ) {
            (map_voice_alias(&h), tail.trim())
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };
    let explicit = voice_override.and_then(map_voice_alias).or(prefix_voice);
    (explicit, body.to_string())
}

/// Collapse whitespace, expand `@file_path` (single line-bounded preview if local), and clamp to `MAX_SPEAK_CHARS`.
pub fn sanitize_tts_text(raw: &str) -> (String, bool) {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= MAX_SPEAK_CHARS {
        return (collapsed, false);
    }
    let mut clipped: String = collapsed.chars().take(MAX_SPEAK_CHARS).collect();
    if let Some(pos) = clipped.rfind(' ')
        && pos > MAX_SPEAK_CHARS / 2
    {
        clipped.truncate(pos);
    }
    (clipped, true)
}

fn active_voice_mode() -> String {
    for key in ["PROM_VOICE_MODE", "GIN_VOICE_MODE"] {
        if let Ok(v) = std::env::var(key) {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "female" | "male" | "auto") {
                return low;
            }
        }
    }
    let profile = home_dir().join(".gintools/data/voice_profile");
    if let Ok(v) = std::fs::read_to_string(profile) {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "female" | "male" | "auto") {
            return low;
        }
    }
    "auto".to_string()
}

static TTS_ACTIVE: AtomicBool = AtomicBool::new(false);
static TTS_ABORT: AtomicBool = AtomicBool::new(false);

fn active_tts_slot() -> &'static Mutex<String> {
    static TEXT: OnceLock<Mutex<String>> = OnceLock::new();
    TEXT.get_or_init(|| Mutex::new(String::new()))
}

struct SpeakingStateGuard;

impl SpeakingStateGuard {
    fn enter(text: &str) -> Self {
        TTS_ABORT.store(false, Ordering::SeqCst);
        if let Ok(mut g) = active_tts_slot().lock() {
            *g = text.to_string();
        }
        TTS_ACTIVE.store(true, Ordering::SeqCst);
        Self
    }
}

impl Drop for SpeakingStateGuard {
    fn drop(&mut self) {
        TTS_ACTIVE.store(false, Ordering::SeqCst);
        if let Ok(mut g) = active_tts_slot().lock() {
            g.clear();
        }
    }
}

/// Immediately abort any in-flight `speak_text` audio playback process.
pub fn stop_speaking() -> bool {
    let was_active = TTS_ACTIVE.load(Ordering::SeqCst);
    TTS_ABORT.store(true, Ordering::SeqCst);
    was_active
}

/// Returns `true` while `speak_text` audio is actively playing aloud.
pub fn is_speaking_now() -> bool {
    TTS_ACTIVE.load(Ordering::SeqCst)
}

/// Returns the text currently being spoken aloud (empty when idle) for mic echo suppression.
pub fn active_tts_text() -> String {
    active_tts_slot()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

fn find_audio_player() -> Option<PathBuf> {
    which_bin(&["pw-play", "paplay", "aplay", "ffplay"], &[])
}

fn wait_child_interruptible(child: &mut Child) -> Result<bool> {
    loop {
        if TTS_ABORT.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(true);
        }
        if let Some(st) = child.try_wait()? {
            if !st.success() {
                bail!("audio player exited with {st}");
            }
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn play_audio_file(player: &Path, audio_path: &Path, wait: bool) -> Result<()> {
    let mut cmd = Command::new(player);
    if player.file_name().and_then(|s| s.to_str()) == Some("ffplay") {
        cmd.args(["-nodisp", "-autoexit", "-loglevel", "quiet"]);
    }
    cmd.arg(audio_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = cmd.spawn()?;
    if wait {
        let _ = wait_child_interruptible(&mut child)?;
    } else {
        let cleanup_path = audio_path.to_path_buf();
        std::thread::spawn(move || {
            let _ = child.wait();
            let _ = std::fs::remove_file(cleanup_path);
        });
    }
    Ok(())
}

fn select_piper_model(lang: &str) -> Option<PathBuf> {
    for var in ["PROM_PIPER_MODEL", "GIN_PIPER_MODEL"] {
        if let Ok(p) = std::env::var(var) {
            let cand = PathBuf::from(p.trim());
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let voices_dir = home_dir().join(".local/share/piper-voices");
    let preferred = if lang == "fr" {
        voices_dir.join("fr_FR-siwis-medium.onnx")
    } else {
        voices_dir.join("en_US-lessac-medium.onnx")
    };
    if preferred.is_file() {
        return Some(preferred);
    }
    let alt = if lang == "fr" {
        voices_dir.join("en_US-lessac-medium.onnx")
    } else {
        voices_dir.join("fr_FR-siwis-medium.onnx")
    };
    if alt.is_file() {
        return Some(alt);
    }
    for dir in [
        voices_dir,
        home_dir().join(".local/share/piper"),
        home_dir().join("piper"),
    ] {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("onnx") && p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn unique_temp_path(ext: &str) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("prom_tts_{}_{ts}.{ext}", std::process::id()))
}

struct WarmKokoroWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl WarmKokoroWorker {
    fn spawn(model: &Path, voices: &Path) -> Option<Self> {
        if !model.is_file() || !voices.is_file() {
            return None;
        }
        let py = which_bin(
            &[],
            &[home_dir().join(".local/share/uv/tools/kokoro-tts/bin/python")],
        )?;
        let script = r#"import json, sys, wave, numpy as np
from kokoro_onnx import Kokoro
k = Kokoro(sys.argv[1], sys.argv[2])
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        samples, sr = k.create(req["text"], voice=req["voice"], speed=1.0, lang=req["lang"])
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with wave.open(req["wav"], "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm)
        print(json.dumps({"ok": True}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "err": str(exc)}), flush=True)"#;

        let mut child = Command::new(&py)
            .args(["-u", "-c", script])
            .arg(model)
            .arg(voices)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdin = child.stdin.take()?;
        let mut stdout = BufReader::new(child.stdout.take()?);
        let mut line = String::new();
        if stdout.read_line(&mut line).is_ok() && line.trim() == "READY" {
            return Some(Self {
                child,
                stdin,
                stdout,
            });
        }
        let _ = child.kill();
        let _ = child.wait();
        None
    }

    fn synth(&mut self, text: &str, voice: &str, lang: &str, wav: &Path) -> bool {
        let req = serde_json::json!({
            "text": text,
            "voice": voice,
            "lang": lang,
            "wav": wav.display().to_string(),
        });
        if writeln!(self.stdin, "{req}").is_err() || self.stdin.flush().is_err() {
            return false;
        }
        let mut line = String::new();
        if self.stdout.read_line(&mut line).ok().unwrap_or(0) == 0 {
            return false;
        }
        serde_json::from_str::<serde_json::Value>(&line)
            .ok()
            .and_then(|v| v.get("ok").and_then(|b| b.as_bool()))
            .unwrap_or(false)
    }
}

impl Drop for WarmKokoroWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn warm_kokoro_slot() -> &'static Mutex<Option<WarmKokoroWorker>> {
    static SLOT: OnceLock<Mutex<Option<WarmKokoroWorker>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Pre-warm persistent Kokoro neural TTS worker in RAM for sub-200ms replies.
pub fn warmup_tts() -> bool {
    let kokoro_dir = home_dir().join(".local/share/kokoro");
    let model = kokoro_dir.join("kokoro-v1.0.onnx");
    let voices = kokoro_dir.join("voices-v1.0.bin");
    let Ok(mut slot) = warm_kokoro_slot().lock() else {
        return false;
    };
    if slot.is_none() {
        *slot = WarmKokoroWorker::spawn(&model, &voices);
    }
    slot.is_some()
}

/// Speak `raw` aloud using local Kokoro, Piper, `spd-say`, `termux-tts-speak`, or `espeak-ng`.
/// When `wait` is `true`, blocks until synthesis and playback finish (preventing mic feedback loops).
pub fn speak_text(raw: &str, voice_override: Option<&str>, wait: bool) -> Result<SpeakReport> {
    let (voice_hint, body) = parse_speak_input(raw, voice_override);
    let body_text = if let Some(rest) = body.strip_prefix('@') {
        let p = rest.trim();
        if p.is_empty() {
            bail!("missing file path after `@`");
        }
        std::fs::read_to_string(p)?
    } else {
        body
    };
    let (text, truncated) = sanitize_tts_text(&body_text);
    if text.is_empty() {
        bail!("nothing to speak");
    }
    let _speaking_guard = SpeakingStateGuard::enter(&text);

    let lang = detect_speech_lang(&text);
    let player = find_audio_player();

    // 1. Kokoro neural TTS
    let kokoro_bin = which_bin(
        &["kokoro-tts", "kokoro"],
        &[home_dir().join(".local/bin/kokoro-tts")],
    );
    let kokoro_dir = home_dir().join(".local/share/kokoro");
    let kokoro_model = kokoro_dir.join("kokoro-v1.0.onnx");
    let kokoro_voices = kokoro_dir.join("voices-v1.0.bin");
    if let Some(play) = player.as_ref()
        && (kokoro_bin.is_some() || (kokoro_model.is_file() && kokoro_voices.is_file()))
    {
        let voice = voice_hint.clone().unwrap_or_else(|| {
            match active_voice_mode().as_str() {
                "male" if lang != "fr" => "am_onyx".to_string(),
                _ if lang == "fr" => "ff_siwis".to_string(),
                _ => "af_kore".to_string(),
            }
        });
        let klang = if voice == "ff_siwis" || lang == "fr" {
            "fr-fr"
        } else {
            "en-us"
        };
        let wav_path = unique_temp_path("wav");
        let _wav_guard = if wait {
            Some(TempFileGuard(wav_path.clone()))
        } else {
            None
        };
        let warm_ok = warm_kokoro_slot().lock().ok().is_some_and(|mut slot| {
            if slot.is_none() {
                *slot = WarmKokoroWorker::spawn(&kokoro_model, &kokoro_voices);
            }
            slot.as_mut()
                .is_some_and(|w| w.synth(&text, &voice, klang, &wav_path))
        });
        if warm_ok
            && std::fs::metadata(&wav_path).map(|m| m.len() > 0).unwrap_or(false)
            && play_audio_file(play, &wav_path, wait).is_ok()
        {
            return Ok(SpeakReport {
                backend: "kokoro".into(),
                voice,
                lang: klang.into(),
                chars: text.chars().count(),
                truncated,
            });
        }
        if let Some(kbin) = kokoro_bin {
            let txt_path = unique_temp_path("txt");
            let _txt_guard = TempFileGuard(txt_path.clone());
            if std::fs::write(&txt_path, &text).is_ok() {
                let mut cmd = Command::new(&kbin);
                cmd.arg(&txt_path)
                    .arg(&wav_path)
                    .args(["--voice", &voice, "--lang", klang]);
                if kokoro_model.is_file() {
                    cmd.arg("--model").arg(&kokoro_model);
                }
                if kokoro_voices.is_file() {
                    cmd.arg("--voices").arg(&kokoro_voices);
                }
                if let Ok(out) = cmd.output()
                    && out.status.success()
                    && std::fs::metadata(&wav_path).map(|m| m.len() > 0).unwrap_or(false)
                    && play_audio_file(play, &wav_path, wait).is_ok()
                {
                    return Ok(SpeakReport {
                        backend: "kokoro".into(),
                        voice,
                        lang: klang.into(),
                        chars: text.chars().count(),
                        truncated,
                    });
                }
            }
        }
    }

    // 2. Piper ONNX TTS
    let piper_bin = which_bin(&["piper"], &[home_dir().join(".venvs/piper/bin/piper")]);
    if let (Some(pbin), Some(play), Some(model)) = (piper_bin, player.as_ref(), select_piper_model(lang)) {
        let wav_path = unique_temp_path("wav");
        let _wav_guard = if wait {
            Some(TempFileGuard(wav_path.clone()))
        } else {
            None
        };
        if let Ok(mut child) = Command::new(&pbin)
            .arg("--model")
            .arg(&model)
            .arg("--output_file")
            .arg(&wav_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut sin) = child.stdin.take() {
                let _ = sin.write_all(text.as_bytes());
            }
            if child.wait().map(|s| s.success()).unwrap_or(false)
                && play_audio_file(play, &wav_path, wait).is_ok()
            {
                return Ok(SpeakReport {
                    backend: "piper".into(),
                    voice: model
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(lang)
                        .to_string(),
                    lang: lang.into(),
                    chars: text.chars().count(),
                    truncated,
                });
            }
        }
    }

    // 3. speech-dispatcher (`spd-say`)
    if let Some(spd) = which_bin(&["spd-say"], &[]) {
        let mut cmd = Command::new(&spd);
        if wait {
            cmd.arg("-w");
        }
        cmd.arg(&text);
        if cmd.status().map(|s| s.success()).unwrap_or(false) {
            return Ok(SpeakReport {
                backend: "spd-say".into(),
                voice: "default".into(),
                lang: lang.into(),
                chars: text.chars().count(),
                truncated,
            });
        }
    }

    // 4. Termux Android TTS
    if let Some(termux) = which_bin(&["termux-tts-speak"], &[])
        && Command::new(&termux)
            .arg(&text)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    {
        return Ok(SpeakReport {
            backend: "termux-tts".into(),
            voice: "default".into(),
            lang: lang.into(),
            chars: text.chars().count(),
            truncated,
        });
    }

    // 5. espeak-ng / espeak fallback
    for bin_name in ["espeak-ng", "espeak"] {
        if let Some(ebin) = which_bin(&[bin_name], &[]) {
            let voice_flag = if lang == "fr" { "fr" } else { "en" };
            let mut cmd = Command::new(&ebin);
            cmd.args(["-v", voice_flag, "--stdin"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if let Ok(mut child) = cmd.spawn() {
                if let Some(mut sin) = child.stdin.take() {
                    let _ = sin.write_all(text.as_bytes());
                }
                if !wait || child.wait().map(|s| s.success()).unwrap_or(false) {
                    return Ok(SpeakReport {
                        backend: bin_name.into(),
                        voice: voice_flag.into(),
                        lang: lang.into(),
                        chars: text.chars().count(),
                        truncated,
                    });
                }
            }
        }
    }

    bail!("no local TTS backend available (`kokoro-tts`, `piper`, `spd-say`, or `espeak-ng`)")
}
