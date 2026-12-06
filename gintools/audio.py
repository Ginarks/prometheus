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


def _resolve_speak_input(arg):
    raw = (arg or "").strip()
    if not raw:
        return None, "error: usage: speak <text or @file_path>"

    if raw.startswith("@"):
        file_arg = raw[1:].strip()
        if not file_arg:
            return None, "error: missing file path after @"
        p = _x(file_arg.split()[0])
        if not os.path.isfile(p):
            return None, f"error: file not found: {p}"
        content = t_read(file_arg, max_lines_per_call=120)
        if content.startswith("error:"):
            return None, content
        cleaned = re.sub(r"\n?--- \[lines [^\n]+ ---\s*$", "", content).strip()
        return cleaned, None

    return raw, None


_AUDIO_BINS_CACHE = None


def _get_audio_bins():
    global _AUDIO_BINS_CACHE
    if _AUDIO_BINS_CACHE is None:
        piper_bin = shutil.which("piper")
        player_bin = shutil.which("pw-play") or shutil.which("aplay") or shutil.which("ffplay")
        _AUDIO_BINS_CACHE = (piper_bin, player_bin)
    return _AUDIO_BINS_CACHE


def _synthesize_and_play(text, voice_model=None):
    piper_bin, player_bin = _get_audio_bins()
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

    return "error: no TTS backend found (install piper, speech-dispatcher/spd-say, or espeak-ng)"


def t_speak(arg):
    text, err = _resolve_speak_input(arg)
    if err:
        return err

    text = " ".join(text.split())
    if not text:
        return "error: nothing to speak"

    truncated = False
    if len(text) > MAX_SPEAK_CHARS:
        text = text[:MAX_SPEAK_CHARS].rsplit(" ", 1)[0]
        truncated = True

    res = _synthesize_and_play(text)
    if res.startswith("error:"):
        return res
    suffix = " [truncated to 2500 chars]" if truncated else ""
    return f"{res} ({len(text)} chars){suffix}"
