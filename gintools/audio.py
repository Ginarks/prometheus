import os
import re
import shutil
import subprocess
import tempfile

from .files import _x, t_read

MAX_SPEAK_CHARS = 2500
VOICES_DIR = os.path.expanduser("~/.local/share/piper-voices")
FR_MODEL = os.path.join(VOICES_DIR, "fr_FR-siwis-medium.onnx")
EN_MODEL = os.path.join(VOICES_DIR, "en_US-lessac-medium.onnx")
VOICE_PROFILE_PATH = os.path.expanduser("~/.gintools/data/voice_profile")

KOKORO_PRESETS = {
    "female": "af_kore",
    "kore": "af_kore",
    "af_kore": "af_kore",
    "male": "am_onyx",
    "onyx": "am_onyx",
    "am_onyx": "am_onyx",
}

_FR_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "est",
    "sont", "en", "dans", "pour", "sur", "avec", "qui", "que", "quoi",
    "dont", "ou", "mais", "donc", "or", "ni", "car", "pas", "plus", "ne",
    "se", "ce", "ces", "cet", "cette", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "nous", "vous", "ils", "elles", "je", "tu", "il",
    "elle", "on", "au", "aux", "par", "vers", "chez", "comme", "tout", "tous",
    "fait", "faire", "etre", "avoir", "bonjour", "salut", "merci",
}

_EN_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "what",
    "how", "why", "when", "where", "which", "have", "has", "had", "are",
    "was", "were", "can", "could", "should", "would", "make", "write",
    "edit", "read", "file", "files", "code", "use", "using", "just", "is",
    "it", "to", "of", "in", "on", "at", "by", "an", "as", "be", "or", "not",
    "your", "you", "we", "they", "he", "she", "hello", "thanks", "test",
}


def get_voice_mode():
    env_mode = os.environ.get("GIN_VOICE_MODE", "").strip().lower()
    if env_mode in ("female", "male", "auto"):
        return env_mode
    try:
        with open(VOICE_PROFILE_PATH, encoding="utf-8") as f:
            val = f.read().strip().lower()
            if val in ("female", "male", "auto"):
                return val
    except OSError:
        pass
    return "female"


def set_voice_mode(mode):
    cleaned = (mode or "").strip().lower()
    if cleaned in ("kore", "af_kore"):
        cleaned = "female"
    elif cleaned in ("onyx", "am_onyx"):
        cleaned = "male"
    if cleaned not in ("female", "male", "auto"):
        raise ValueError(f"invalid voice mode '{mode}' (expected female, male, or auto)")
    os.makedirs(os.path.dirname(VOICE_PROFILE_PATH), exist_ok=True)
    with open(VOICE_PROFILE_PATH, "w", encoding="utf-8") as f:
        f.write(cleaned + "\n")
    return cleaned


def _select_voice_model(text, voice_model=None):
    if voice_model and os.path.isfile(_x(voice_model)):
        return _x(voice_model), "explicit"

    fr_exists = os.path.isfile(FR_MODEL)
    en_exists = os.path.isfile(EN_MODEL)

    if fr_exists or en_exists:
        low = (text or "").lower()
        fr_score = 0
        en_score = 0

        if re.search(r"[àâçéèêëîïôùûüÿœæ]", low):
            fr_score += 3

        words = re.findall(r"[a-zàâçéèêëîïôùûüÿœæ']+", low)
        for w in words:
            w_clean = w.strip("'")
            if w_clean in _FR_STOPWORDS:
                fr_score += 2
            if w_clean in _EN_STOPWORDS:
                en_score += 2
            if w.startswith(("l'", "d'", "j'", "n'", "m'", "t'", "s'", "c'", "qu'")):
                fr_score += 2

        if fr_exists and not en_exists:
            return FR_MODEL, "fr"
        if en_exists and not fr_exists:
            return EN_MODEL, "en"
        if fr_score > en_score:
            return FR_MODEL, "fr"
        if en_score > fr_score:
            return EN_MODEL, "en"
        return EN_MODEL, "en"

    env_model = os.environ.get("GIN_PIPER_MODEL", "").strip()
    if env_model and os.path.isfile(_x(env_model)):
        return _x(env_model), "env"

    return "", "none"


def _extract_inline_voice_hint(text):
    m = re.match(r"^\s*(female|male|kore|onyx|af_kore|am_onyx)\s*:\s*(.+)$", text or "", flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None, text
    hint = KOKORO_PRESETS.get(m.group(1).lower())
    return hint, m.group(2).strip()


def _resolve_speak_input(arg):
    raw = (arg or "").strip()
    if not raw:
        return None, None, "error: usage: speak [male:|female:] <text or @file_path>"

    hint_voice, rest = _extract_inline_voice_hint(raw)
    if not rest:
        return None, None, "error: nothing to speak"

    if rest.startswith("@"):
        file_arg = rest[1:].strip()
        if not file_arg:
            return None, None, "error: missing file path after @"
        p = _x(file_arg.split()[0])
        if not os.path.isfile(p):
            return None, None, f"error: file not found: {p}"
        content = t_read(file_arg, max_lines_per_call=120)
        if content.startswith("error:"):
            return None, None, content
        cleaned = re.sub(r"\n?--- \[lines [^\n]+ ---\s*$", "", content).strip()
        return cleaned, hint_voice, None

    return rest, hint_voice, None


_AUDIO_BINS_CACHE = None


def _get_audio_bins():
    global _AUDIO_BINS_CACHE
    if _AUDIO_BINS_CACHE is None:
        piper_bin = shutil.which("piper")
        player_bin = shutil.which("pw-play") or shutil.which("aplay") or shutil.which("ffplay")
        _AUDIO_BINS_CACHE = (piper_bin, player_bin)
    return _AUDIO_BINS_CACHE


KOKORO_DIR = os.path.expanduser("~/.local/share/kokoro")
KOKORO_MODEL = os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(KOKORO_DIR, "voices-v1.0.bin")


def _try_kokoro(text, voice_id, player_bin):
    if not voice_id or not player_bin:
        return None
    kokoro_bin = shutil.which("kokoro-tts") or shutil.which("kokoro")
    if not kokoro_bin:
        return None
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as tf_in:
        txt_path = tf_in.name
        tf_in.write(text)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_out:
        wav_path = tf_out.name
    try:
        cmd = [kokoro_bin, txt_path, wav_path, "--voice", voice_id, "--lang", "en-us"]
        if os.path.isfile(KOKORO_MODEL):
            cmd.extend(["--model", KOKORO_MODEL])
        if os.path.isfile(KOKORO_VOICES):
            cmd.extend(["--voices", KOKORO_VOICES])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.isfile(wav_path) or os.path.getsize(wav_path) == 0:
            return None
        play_cmd = (
            [player_bin, "-nodisp", "-autoexit", wav_path]
            if os.path.basename(player_bin) == "ffplay"
            else [player_bin, wav_path]
        )
        p2 = subprocess.run(play_cmd, capture_output=True, text=True, timeout=120)
        if p2.returncode == 0:
            return f"spoken (kokoro:{voice_id})"
        return None
    except Exception:
        return None
    finally:
        for fp in (txt_path, wav_path):
            if os.path.exists(fp):
                os.remove(fp)

def _synthesize_and_play(text, voice_model=None, voice_hint=None):
    piper_bin, player_bin = _get_audio_bins()
    active_mode = get_voice_mode()
    kokoro_voice = voice_hint or (KOKORO_PRESETS.get(active_mode) if active_mode in ("female", "male") else None)

    kokoro_res = _try_kokoro(text, kokoro_voice, player_bin)
    if kokoro_res:
        return kokoro_res

    model_path, voice_tag = _select_voice_model(text, voice_model=voice_model)

    if piper_bin and player_bin and model_path and os.path.isfile(model_path):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = tf.name
        try:
            p1 = subprocess.run(
                [piper_bin, "--model", model_path, "--output_file", wav_path],
                input=text,
                text=True,
                capture_output=True,
                timeout=60,
            )
            if p1.returncode != 0:
                return f"error: piper failed: {(p1.stderr or '').strip()[:300]}"

            play_cmd = (
                [player_bin, "-nodisp", "-autoexit", wav_path]
                if os.path.basename(player_bin) == "ffplay"
                else [player_bin, wav_path]
            )
            p2 = subprocess.run(play_cmd, capture_output=True, text=True, timeout=120)
            if p2.returncode != 0:
                return f"error: audio player failed: {(p2.stderr or '').strip()[:300]}"
            return f"spoken (piper:{voice_tag})"
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    for spd_bin in (shutil.which("spd-say"),):
        if spd_bin:
            r = subprocess.run([spd_bin, "-w", text], capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                return "spoken (spd-say)"

    for espeak_bin in (shutil.which("espeak-ng"), shutil.which("espeak")):
        if espeak_bin:
            r = subprocess.run([espeak_bin, "--stdin"], input=text, text=True, capture_output=True, timeout=120)
            if r.returncode == 0:
                return f"spoken ({os.path.basename(espeak_bin)})"
            return f"error: {os.path.basename(espeak_bin)} failed: {(r.stderr or '').strip()[:300]}"

    return "error: no TTS backend found (install kokoro, piper, speech-dispatcher/spd-say, or espeak-ng)"


def t_speak(arg):
    text, voice_hint, err = _resolve_speak_input(arg)
    if err:
        return err

    text = " ".join(text.split())
    if not text:
        return "error: nothing to speak"

    truncated = False
    if len(text) > MAX_SPEAK_CHARS:
        text = text[:MAX_SPEAK_CHARS].rsplit(" ", 1)[0]
        truncated = True

    res = _synthesize_and_play(text, voice_hint=voice_hint)
    if res.startswith("error:"):
        return res
    suffix = " [truncated to 2500 chars]" if truncated else ""
    return f"{res} ({len(text)} chars){suffix}"
