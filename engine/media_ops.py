"""Native v2 media & document helpers: PDF/EPUB extraction, multimodal vision, and TTS audio."""

from __future__ import annotations

from array import array
import base64
from collections.abc import Callable
from contextlib import contextmanager
from html.parser import HTMLParser
import io
import json
import logging
logger = logging.getLogger("prometheus.media_ops")
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
import xml.etree.ElementTree as ET
import atexit
import shlex
import signal
import zipfile
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from core.state import DATA_DIR
from engine.fs_ops import native_read, resolve_cwd_path

try:
    import ollama
except ImportError:
    ollama = None  # type: ignore[assignment]

try:
    from PIL import Image as _PilImage
except ImportError:
    _PilImage = None  # type: ignore[assignment]

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
DEFAULT_VISION_PROMPT = "Describe this image clearly and concisely. Extract any visible text accurately."
DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"

MAX_SPEAK_CHARS = 2500
VOICES_DIR = Path(os.path.expanduser("~/.local/share/piper-voices"))
PIPER_VOICE_DIRS: tuple[Path, ...] = (
    VOICES_DIR,
    Path(os.path.expanduser("~/.local/share/piper")),
    Path(os.path.expanduser("~/piper")),
)
FR_MODEL = VOICES_DIR / "fr_FR-siwis-medium.onnx"
EN_MODEL = VOICES_DIR / "en_US-lessac-medium.onnx"
VOICE_PROFILE_PATH = DATA_DIR / "voice_profile"
TERMUX_VOICE_LOCK_PATH = DATA_DIR / "termux_voice.lock"
TERMUX_VOICE_STATE_PATH = DATA_DIR / "termux_voice_state.json"
_TERMUX_REC_THREAD_LOCK = threading.Lock()
_OWNED_TERMUX_REC_PATH: str | None = None
KOKORO_DIR = Path(os.path.expanduser("~/.local/share/kokoro"))
KOKORO_MODEL = KOKORO_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = KOKORO_DIR / "voices-v1.0.bin"

KOKORO_PRESETS = {
    "female": "af_kore",
    "kore": "af_kore",
    "af_kore": "af_kore",
    "male": "am_onyx",
    "onyx": "am_onyx",
    "am_onyx": "am_onyx",
    "fr": "ff_siwis",
    "french": "ff_siwis",
    "siwis": "ff_siwis",
    "ff_siwis": "ff_siwis",
}

_FR_STOPWORDS = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "est",
    "sont", "en", "dans", "pour", "sur", "avec", "qui", "que", "quoi",
    "dont", "ou", "mais", "donc", "or", "ni", "car", "pas", "plus", "ne",
    "se", "ce", "ces", "cet", "cette", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "nous", "vous", "ils", "elles", "je", "tu", "il",
    "elle", "on", "au", "aux", "par", "vers", "chez", "comme", "tout", "tous",
    "fait", "faire", "etre", "avoir", "bonjour", "salut", "merci",
})

_EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "what",
    "how", "why", "when", "where", "which", "have", "has", "had", "are",
    "was", "were", "can", "could", "should", "would", "make", "write",
    "edit", "read", "file", "files", "code", "use", "using", "just", "is",
    "it", "to", "of", "in", "on", "at", "by", "an", "as", "be", "or", "not",
    "your", "you", "we", "they", "he", "she", "hello", "thanks", "test",
})


class _EpubTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._buf: list[str] = []

    def handle_data(self, data: str) -> None:
        cleaned = " ".join(data.split())
        if cleaned:
            self._buf.append(cleaned)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._buf.append("\n")

    def text(self) -> str:
        out = " ".join(self._buf)
        out = re.sub(r" *\n *", "\n", out)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()


def read_pdf_lines(path: str | os.PathLike[str]) -> list[str]:
    """Extract layout-preserved lines from a PDF via pdftotext."""
    bin_path = shutil.which("pdftotext") or "/usr/bin/pdftotext"
    if not os.path.exists(bin_path):
        raise RuntimeError("pdftotext binary not installed")
    res = subprocess.run(
        [bin_path, "-layout", str(path), "-"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    if res.returncode != 0:
        raise RuntimeError((res.stderr or "pdftotext failed").strip())
    return res.stdout.splitlines(keepends=True)


def read_epub_lines(path: str | os.PathLike[str]) -> list[str]:
    """Extract readable spine chapter lines from an EPUB archive."""
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "opf": "http://www.idpf.org/2007/opf"}
    lines: list[str] = []
    with zipfile.ZipFile(str(path), "r") as zf:
        c_root = ET.fromstring(zf.read("META-INF/container.xml"))
        rf = c_root.find(".//c:rootfile", ns)
        if rf is None or not rf.attrib.get("full-path"):
            raise RuntimeError("missing OPF path in META-INF/container.xml")
        opf_path = rf.attrib["full-path"]
        opf_dir = os.path.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))
        manifest = {
            it.attrib["id"]: it.attrib["href"]
            for it in opf_root.findall(".//opf:manifest/opf:item", ns)
            if it.attrib.get("id") and it.attrib.get("href")
        }
        docs = [
            os.path.normpath(os.path.join(opf_dir, manifest[ref.attrib.get("idref", "")]))
            if opf_dir
            else os.path.normpath(manifest[ref.attrib.get("idref", "")])
            for ref in opf_root.findall(".//opf:spine/opf:itemref", ns)
            if manifest.get(ref.attrib.get("idref", ""))
        ]
        if not docs:
            docs = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for name in docs:
            try:
                html_str = zf.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            parser = _EpubTextParser()
            parser.feed(html_str)
            body = parser.text()
            if body:
                lines.append(f"=== {name} ===\n")
                lines.extend(body.splitlines(keepends=True))
                lines.append("\n")
    return lines


def _parse_see_arg(arg: str) -> tuple[str, str]:
    raw = (arg or "").strip()
    if not raw:
        return "", DEFAULT_VISION_PROMPT
    if raw[0] in ('"', "'"):
        q = raw[0]
        end_q = raw.find(q, 1)
        if end_q != -1:
            return raw[1:end_q], (raw[end_q + 1 :].strip() or DEFAULT_VISION_PROMPT)
        return raw[1:], DEFAULT_VISION_PROMPT
    parts = raw.split(None, 1)
    return parts[0], (parts[1].strip() if len(parts) > 1 and parts[1].strip() else DEFAULT_VISION_PROMPT)


def _vision_max_side() -> int:
    try:
        return max(0, int((os.environ.get("GIN_VISION_MAX_SIDE", "1024") or "1024").strip()))
    except ValueError:
        return 1024


def _prepare_image_bytes(img_path: Path) -> tuple[bytes, str]:
    max_side = _vision_max_side()
    if _PilImage is not None and max_side > 0:
        try:
            with _PilImage.open(img_path) as im:
                if not getattr(im, "is_animated", False):
                    w, h = im.size
                    if max(w, h) > max_side:
                        scale = max_side / float(max(w, h))
                        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                        resized = im.resize(new_size, _PilImage.Resampling.LANCZOS)
                        fmt = (im.format or "PNG").upper()
                        buf = io.BytesIO()
                        if fmt in ("JPG", "JPEG") or im.mode in ("RGBA", "LA", "P"):
                            resized.convert("RGB").save(buf, format="JPEG", quality=90, optimize=True)
                            return buf.getvalue(), "image/jpeg"
                        out_fmt = fmt if fmt in ("PNG", "WEBP") else "PNG"
                        resized.save(buf, format=out_fmt, optimize=True)
                        return buf.getvalue(), f"image/{out_fmt.lower()}"
        except Exception:
            pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if _PilImage is None and max_side > 0 and ffmpeg_bin:
        with tempfile.NamedTemporaryFile(prefix="gin_vis_", suffix=".jpg", delete=False) as tf:
            out_file = Path(tf.name)
        vf = f"scale='if(gte(iw,ih),min({max_side},iw),-2)':'if(gt(ih,iw),min({max_side},ih),-2)'"
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", str(img_path), "-vf", vf, "-q:v", "3", str(out_file)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
                return out_file.read_bytes(), "image/jpeg"
        except Exception:
            pass
        finally:
            out_file.unlink(missing_ok=True)

    mime = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
    return img_path.read_bytes(), mime


def native_see(
    arg: str,
    *,
    cwd: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str:
    """Inspect an image or 3D mesh (.glb/.obj/.stl) adaptively (`fast|auto|detailed|ocr|ui|3d|diff|meta`)."""
    from engine.vision_ops import (
        MESH_EXTS,
        MODE_CONFIGS,
        format_image_meta,
        inspect_image_meta,
        parse_see_request,
        prepare_vision_payload,
        render_mesh_for_see,
    )

    req = parse_see_request(arg)
    if not req.primary_path.strip():
        return (
            "error: usage: see <image_or_3d_path> [| fast|auto|detailed|ocr|ui|3d|diff|meta] "
            "[| zoom:face|hands|top|...] [| compare:<other>] [| question]"
        )
    target = resolve_cwd_path(req.primary_path, cwd).resolve()
    if not target.is_file():
        return f"error: file not found: {target}"
    ext = target.suffix.lower()
    if ext not in IMAGE_EXTS and ext not in MESH_EXTS:
        allowed = ", ".join(sorted(IMAGE_EXTS | MESH_EXTS))
        return f"error: unsupported visual format '{ext}' (expected {allowed})"

    compare_target: Path | None = None
    if req.compare_path.strip():
        compare_target = resolve_cwd_path(req.compare_path, cwd).resolve()
        if not compare_target.is_file():
            return f"error: comparison file not found: {compare_target}"
        c_ext = compare_target.suffix.lower()
        if c_ext not in IMAGE_EXTS and c_ext not in MESH_EXTS:
            return f"error: unsupported comparison format '{c_ext}'"

    mode_cfg = MODE_CONFIGS.get(req.mode, MODE_CONFIGS["auto"])
    prompt = req.prompt or mode_cfg.default_prompt
    temp_renders: list[Path] = []
    try:
        effective_img = target
        effective_zoom = req.zoom
        if ext in MESH_EXTS:
            with tempfile.NamedTemporaryFile(prefix="gin_see_3d_", suffix=".png", delete=False) as tf:
                tmp_png = Path(tf.name)
            temp_renders.append(tmp_png)
            render_res = 512 if req.mode == "fast" else (1024 if req.mode == "detailed" else 768)
            ok_ren, msg_ren = render_mesh_for_see(target, tmp_png, zoom=req.zoom, res=render_res)
            if not ok_ren:
                return f"error: {msg_ren}"
            effective_img = tmp_png
            effective_zoom = ""

        effective_cmp: Path | None = compare_target
        if compare_target is not None and compare_target.suffix.lower() in MESH_EXTS:
            with tempfile.NamedTemporaryFile(prefix="gin_see_3dc_", suffix=".png", delete=False) as tf:
                tmp_cmp = Path(tf.name)
            temp_renders.append(tmp_cmp)
            ok_rc, msg_rc = render_mesh_for_see(compare_target, tmp_cmp, zoom=req.zoom, res=768)
            if not ok_rc:
                return f"error: {msg_rc}"
            effective_cmp = tmp_cmp

        meta = inspect_image_meta(effective_img)
        if req.mode == "meta":
            meta_line = format_image_meta(meta)
            if effective_cmp is not None:
                meta_line += "\n" + format_image_meta(inspect_image_meta(effective_cmp))
            return meta_line

        blank_prefix = ""
        if ext == ".glb":
            try:
                from engine.asset_ops import inspect_glb_materials

                gm = inspect_glb_materials(target)
                if gm.get("ok"):
                    warn_s = " [WARNING: UNTEXTURED / NO MATERIALS — do NOT assume painted colors!]" if gm.get("untextured") else ""
                    blank_prefix += (
                        f"[glb_audit] meshes={gm['meshes']} mats={gm['materials']} tex={gm['textures']} "
                        f"imgs={gm['images']} joints={gm['joints']} morphs={gm['morphs']} anims={gm['animations']}{warn_s}\n"
                    )
            except Exception:
                pass
        if meta.get("is_blank") and effective_cmp is None:
            blank_prefix += f"{format_image_meta(meta)}\n"

        env_max_side = _vision_max_side() if req.mode == "auto" else mode_cfg.max_side
        raw_bytes, mime = prepare_vision_payload(
            effective_img,
            mode=req.mode,
            zoom=effective_zoom,
            compare_path=effective_cmp,
            max_side_override=env_max_side,
        )

        from core.config import get_env_first
        from engine.remote import normalize_online_mode, normalize_require_vpn, remote_chat_vision, resolve_remote_api_key

        eff_online = normalize_online_mode(
            online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
        )
        eff_vpn = normalize_require_vpn(
            require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
        )

        def _try_remote() -> tuple[bool, str]:
            return remote_chat_vision(
                prompt=prompt,
                image_bytes=raw_bytes,
                mime=mime,
                require_vpn=eff_vpn,
                model_override=(model or ""),
                max_tokens=mode_cfg.max_tokens,
                max_chars=mode_cfg.max_chars,
                detail=req.mode,
            )

        if eff_online == "online":
            ok_r, txt_r = _try_remote()
            if ok_r:
                return f"{blank_prefix}{txt_r}".strip()
            if resolve_remote_api_key():
                return f"error: {txt_r}"

        def _pick_vision_model_name(names: list[str]) -> str:
            for kw in ("vl", "vision", "llava", "minicpm", "internvl", "gemma3", "gemma4"):
                for m_name in names:
                    if kw in m_name.lower():
                        return m_name
            return ""

        def _query_ollama_http(img_bytes: bytes, target_m: str) -> tuple[bool, str]:
            ollama_url = (
                get_env_first("GIN_OLLAMA_URL", default="http://127.0.0.1:11434") or "http://127.0.0.1:11434"
            ).rstrip("/")
            chosen = target_m
            if not chosen:
                try:
                    req_tags = urllib.request.Request(f"{ollama_url}/api/tags", headers={"User-Agent": "gintools/2.0"})
                    with urllib.request.urlopen(req_tags, timeout=2.0) as resp:
                        tags_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    names = [
                        str(m.get("name") or "")
                        for m in (tags_data.get("models") or [])
                        if isinstance(m, dict) and m.get("name")
                    ]
                    chosen = _pick_vision_model_name(names)
                except Exception as exc:
                    return False, f"ollama tags unavailable ({exc})"
            if not chosen:
                return False, "no Ollama vision model found (set GIN_VISION_MODEL)"
            try:
                payload_o = {
                    "model": chosen,
                    "stream": False,
                    "keep_alive": "15s",
                    "options": {"num_predict": int(mode_cfg.max_tokens)},
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [base64.b64encode(img_bytes).decode("ascii")],
                        }
                    ],
                }
                req_chat = urllib.request.Request(
                    f"{ollama_url}/api/chat",
                    data=json.dumps(payload_o).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": "gintools/2.0"},
                    method="POST",
                )
                with urllib.request.urlopen(req_chat, timeout=120.0) as resp:
                    chat_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                txt = str(((chat_data.get("message") or {}).get("content")) or "").strip()
                return (True, txt[: mode_cfg.max_chars]) if txt else (False, f"empty vision response from {chosen}")
            except Exception as exc:
                return False, f"ollama vision failed ({exc})"

        llama_url = (
            base_url or get_env_first("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL", default=DEFAULT_LLAMA_URL)
        ) or DEFAULT_LLAMA_URL
        vis_mode = get_env_first("GIN_VISION_MODE", "GIN_LLAMA_VISION", default="auto").lower()
        local_err = ""
        if vis_mode not in ("0", "false", "no", "off", "ollama"):
            try:
                req_m = urllib.request.Request(
                    llama_url.rstrip("/") + "/v1/models", headers={"User-Agent": "gintools/2.0"}
                )
                with urllib.request.urlopen(req_m, timeout=2.0) as resp:
                    models_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                m_list = models_data.get("data") or []
                item0 = m_list[0] if m_list and isinstance(m_list[0], dict) else {}
                llama_model = model or str(item0.get("id") or "default")
                arch = item0.get("architecture") if isinstance(item0.get("architecture"), dict) else {}
                mods = arch.get("input_modalities") if isinstance(arch.get("input_modalities"), list) else None
                if mods is not None and "image" not in [str(x).lower() for x in mods]:
                    local_err = f"llama-server ({llama_model}) is text-only (--no-mmproj)"
                else:
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    payload = {
                        "model": llama_model,
                        "max_tokens": int(mode_cfg.max_tokens),
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                ],
                            }
                        ],
                    }
                    req_v = urllib.request.Request(
                        llama_url.rstrip("/") + "/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "User-Agent": "gintools/2.0"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_v, timeout=120.0) as resp:
                        out_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    choices = out_data.get("choices") or []
                    content = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""
                    content = content.strip()
                    if content:
                        return f"{blank_prefix}{content[: mode_cfg.max_chars]}".strip()
                    local_err = f"empty vision response from llama-server ({llama_model})"
            except Exception as exc:
                local_err = f"llama-server vision failed ({exc})"

        target_model = (model or os.environ.get("GIN_VISION_MODEL", "")).strip()
        if ollama is not None:
            eff_ollama_m = target_model
            if not eff_ollama_m:
                try:
                    resp = ollama.list()
                    names = [str(getattr(item, "model", "") or "") for item in (getattr(resp, "models", None) or [])]
                    eff_ollama_m = _pick_vision_model_name(names)
                except Exception:
                    pass
            if eff_ollama_m:
                try:
                    res = ollama.chat(
                        model=eff_ollama_m,
                        messages=[{"role": "user", "content": prompt, "images": [raw_bytes]}],
                    )
                    msg = getattr(res, "message", None)
                    content = (getattr(msg, "content", "") if msg is not None else "") or (
                        ((res.get("message") or {}).get("content")) if isinstance(res, dict) else ""
                    )
                    content = str(content or "").strip()
                    if content:
                        return f"{blank_prefix}{content[: mode_cfg.max_chars]}".strip()
                    local_err = f"empty vision response from {eff_ollama_m}"
                except Exception as exc:
                    local_err = f"{local_err}; ollama vision failed ({exc})" if local_err else f"ollama vision failed ({exc})"
        else:
            ok_o, txt_o = _query_ollama_http(raw_bytes, target_model)
            if ok_o:
                return f"{blank_prefix}{txt_o}".strip()
            local_err = f"{local_err}; {txt_o}" if local_err else txt_o

        if eff_online == "hybrid":
            ok_r, txt_r = _try_remote()
            if ok_r:
                return f"{blank_prefix}{txt_r}".strip()
            return f"error: {local_err}; remote fallback failed ({txt_r})"
        return f"error: {local_err or 'no local or remote vision backend available'}"
    finally:
        for tp in temp_renders:
            tp.unlink(missing_ok=True)


def get_voice_mode() -> str:
    env_mode = os.environ.get("GIN_VOICE_MODE", "").strip().lower()
    if env_mode in ("female", "male", "auto"):
        return env_mode
    try:
        from core.settings import load_settings

        tts = str(load_settings().get("tts_voice") or "").strip().lower()
        if tts in ("female", "male"):
            return tts
    except Exception:
        pass
    try:
        val = VOICE_PROFILE_PATH.read_text(encoding="utf-8").strip().lower()
        if val in ("female", "male", "auto"):
            return val
    except OSError:
        pass
    return "female"


def _detect_speech_lang(text: str) -> str:
    low = (text or "").lower()
    fr_score = 3 if re.search(r"[àâçéèêëîïôùûüÿœæ]", low) else 0
    en_score = 0
    for w in re.findall(r"[a-zàâçéèêëîïôùûüÿœæ']+", low):
        wc = w.strip("'")
        if wc in _FR_STOPWORDS:
            fr_score += 2
        if wc in _EN_STOPWORDS:
            en_score += 2
        if w.startswith(("l'", "d'", "j'", "n'", "m'", "t'", "s'", "c'", "qu'")):
            fr_score += 2
    return "fr" if fr_score > en_score else "en"


def _select_voice_model(text: str) -> tuple[str, str]:
    fr_exists = FR_MODEL.is_file()
    en_exists = EN_MODEL.is_file()
    if fr_exists or en_exists:
        lang = _detect_speech_lang(text)
        if fr_exists and not en_exists:
            return str(FR_MODEL), "fr"
        if en_exists and not fr_exists:
            return str(EN_MODEL), "en"
        return (str(FR_MODEL), "fr") if lang == "fr" else (str(EN_MODEL), "en")

    env_model = os.environ.get("GIN_PIPER_MODEL", "").strip()
    if env_model:
        ep = Path(os.path.expanduser(env_model))
        if ep.is_file():
            return str(ep), "env"
    lang = _detect_speech_lang(text)
    all_onnx = [
        p
        for base in PIPER_VOICE_DIRS
        if base.is_dir()
        for p in sorted(base.rglob("*.onnx"))
        if p.is_file()
    ]
    if all_onnx:
        pref = "fr_" if lang == "fr" else "en_"
        matched = next((p for p in all_onnx if p.name.lower().startswith(pref)), all_onnx[0])
        return str(matched), ("fr" if matched.name.lower().startswith("fr_") else "en")
    return "", "none"


def native_speak(arg: str, *, cwd: str | None = None) -> str:
    """Speak text or @file content using kokoro, piper, spd-say, or espeak-ng."""
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: speak [male:|female:] <text or @file_path>"

    m = re.match(r"^\s*(female|male|kore|onyx|af_kore|am_onyx|fr|french|siwis|ff_siwis)\s*:\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    voice_hint = KOKORO_PRESETS.get(m.group(1).lower()) if m else None
    rest = m.group(2).strip() if m else raw
    if not rest:
        return "error: nothing to speak"

    if rest.startswith("@"):
        file_arg = rest[1:].strip()
        if not file_arg:
            return "error: missing file path after @"
        content = native_read(file_arg, cwd=cwd, max_lines_per_call=120)
        if content.startswith("error:"):
            return content
        text = re.sub(r"\n?--- \[lines [^\n]+ ---\s*$", "", content).strip()
    else:
        text = rest

    text = " ".join(text.split())
    if not text:
        return "error: nothing to speak"
    truncated = False
    if len(text) > MAX_SPEAK_CHARS:
        text = text[:MAX_SPEAK_CHARS].rsplit(" ", 1)[0]
        truncated = True

    player_bin = (
        shutil.which("pw-play")
        or shutil.which("paplay")
        or shutil.which("aplay")
        or shutil.which("ffplay")
    )
    piper_bin = shutil.which("piper")
    kokoro_bin = shutil.which("kokoro-tts") or shutil.which("kokoro")
    active_mode = get_voice_mode()
    lang_tag = _detect_speech_lang(text)
    if voice_hint:
        kokoro_voice: str | None = voice_hint
    elif active_mode in ("female", "male"):
        kokoro_voice = KOKORO_PRESETS.get(active_mode)
    elif active_mode == "auto":
        kokoro_voice = "ff_siwis" if lang_tag == "fr" else "af_kore"
    else:
        kokoro_voice = None
    if kokoro_voice == "af_kore" and lang_tag == "fr" and not voice_hint:
        kokoro_voice = "ff_siwis"
    kokoro_lang = "fr-fr" if kokoro_voice == "ff_siwis" else "en-us"

    result = ""
    if kokoro_bin and kokoro_voice and player_bin:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as tf_in:
            txt_p = Path(tf_in.name)
            tf_in.write(text)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_out:
            wav_p = Path(tf_out.name)
        try:
            cmd = [kokoro_bin, str(txt_p), str(wav_p), "--voice", kokoro_voice, "--lang", kokoro_lang]
            if KOKORO_MODEL.is_file():
                cmd.extend(["--model", str(KOKORO_MODEL)])
            if KOKORO_VOICES.is_file():
                cmd.extend(["--voices", str(KOKORO_VOICES)])
            r1 = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r1.returncode == 0 and wav_p.is_file() and wav_p.stat().st_size > 0:
                play_cmd = [player_bin, "-nodisp", "-autoexit", str(wav_p)] if os.path.basename(player_bin) == "ffplay" else [player_bin, str(wav_p)]
                r2 = subprocess.run(play_cmd, capture_output=True, text=True, timeout=120)
                if r2.returncode == 0:
                    result = f"spoken (kokoro:{kokoro_voice})"
        finally:
            txt_p.unlink(missing_ok=True)
            wav_p.unlink(missing_ok=True)

    if not result:
        model_path, voice_tag = _select_voice_model(text)
        if piper_bin and player_bin and model_path:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_w:
                wav_p = Path(tf_w.name)
            try:
                p1 = subprocess.run([piper_bin, "--model", model_path, "--output_file", str(wav_p)], input=text, text=True, capture_output=True, timeout=60)
                if p1.returncode != 0:
                    return f"error: piper failed: {(p1.stderr or '').strip()[:300]}"
                play_cmd = [player_bin, "-nodisp", "-autoexit", str(wav_p)] if os.path.basename(player_bin) == "ffplay" else [player_bin, str(wav_p)]
                p2 = subprocess.run(play_cmd, capture_output=True, text=True, timeout=120)
                if p2.returncode != 0:
                    return f"error: audio player failed: {(p2.stderr or '').strip()[:300]}"
                result = f"spoken (piper:{voice_tag})"
            finally:
                wav_p.unlink(missing_ok=True)

    if not result:
        spd_bin = shutil.which("spd-say")
        if spd_bin:
            r_spd = subprocess.run([spd_bin, "-w", text], capture_output=True, text=True, timeout=120)
            if r_spd.returncode == 0:
                result = "spoken (spd-say)"

    if not result:
        t_tts = shutil.which("termux-tts-speak")
        if t_tts:
            r_tts = subprocess.run([t_tts, text], capture_output=True, text=True, timeout=120)
            if r_tts.returncode == 0:
                result = "spoken (termux-tts)"

    if not result:
        for espeak_bin in (shutil.which("espeak-ng"), shutil.which("espeak")):
            if espeak_bin:
                r_esp = subprocess.run([espeak_bin, "--stdin"], input=text, text=True, capture_output=True, timeout=120)
                if r_esp.returncode == 0:
                    result = f"spoken ({os.path.basename(espeak_bin)})"
                    break
                return f"error: {os.path.basename(espeak_bin)} failed: {(r_esp.stderr or '').strip()[:300]}"

    if not result and player_bin:
        try:
            from core.config import get_env_first
            from engine.remote import (
                normalize_online_mode,
                normalize_require_vpn,
                resolve_remote_api_key,
                send_remote_tts,
            )

            eff_online = normalize_online_mode(get_env_first("GIN_ONLINE_MODE", default="offline"))
            if eff_online in ("hybrid", "online") and resolve_remote_api_key():
                eff_vpn = normalize_require_vpn(get_env_first("GIN_REQUIRE_VPN", default="mullvad"))
                ok_tts, audio_bytes = send_remote_tts(text, require_vpn=eff_vpn)
                if ok_tts and audio_bytes:
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf_a:
                        mp3_p = Path(tf_a.name)
                        tf_a.write(audio_bytes)
                    try:
                        ff_bin = shutil.which("ffplay") or player_bin
                        play_cmd = [ff_bin, "-nodisp", "-autoexit", str(mp3_p)] if os.path.basename(ff_bin) == "ffplay" else [ff_bin, str(mp3_p)]
                        r_tts = subprocess.run(play_cmd, capture_output=True, text=True, timeout=120)
                        if r_tts.returncode == 0:
                            result = "spoken (nanogpt-tts)"
                    finally:
                        mp3_p.unlink(missing_ok=True)
        except Exception:
            pass

    if not result:
        return "error: no TTS backend found (install kokoro, piper, speech-dispatcher/spd-say, or espeak-ng)"
    suffix = " [truncated to 2500 chars]" if truncated else ""
    return f"{result} ({len(text)} chars){suffix}"


def _find_whisper_model() -> str:
    env_model = os.environ.get("GIN_WHISPER_MODEL", "").strip()
    if env_model:
        p = Path(os.path.expanduser(env_model))
        if p.is_file():
            return str(p)
    for base in (
        Path.home() / ".cache" / "whisper",
        Path.home() / ".local" / "share" / "whisper",
        Path.home() / "whisper.cpp" / "models",
    ):
        if base.is_dir():
            cand = next((f for f in sorted(base.glob("ggml-*.bin")) if f.is_file()), None)
            if cand is not None:
                return str(cand)
    return ""


def _pcm_rms(chunk: bytes) -> float:
    """Compute RMS energy for 16-bit signed little-endian PCM frames."""
    n_samples = len(chunk) // 2
    if n_samples <= 0:
        return 0.0
    samples = array("h")
    samples.frombytes(chunk[: n_samples * 2])
    if len(samples) == 0:
        return 0.0
    total = sum(s * s for s in samples)
    return math.sqrt(total / len(samples))


def _whisper_env() -> dict[str, str]:
    """Return subprocess env for whisper-cli, respecting optional GIN_WHISPER_LIB_DIR."""
    env = dict(os.environ)
    custom = env.get("GIN_WHISPER_LIB_DIR", "").strip()
    if custom and Path(custom).is_dir():
        cur = env.get("LD_LIBRARY_PATH", "")
        cur_parts = [p for p in cur.split(os.pathsep) if p] if cur else []
        if custom not in cur_parts:
            cur_parts.append(custom)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(cur_parts)
    return env


def list_audio_sources() -> tuple[str, list[dict[str, str]]]:
    """Inspect PipeWire/PulseAudio capture sources via `pactl`, returning `(default_name, sources)`."""
    pactl = shutil.which("pactl")
    if not pactl:
        return "", []
    try:
        r_def = subprocess.run([pactl, "get-default-source"], capture_output=True, text=True, timeout=2.0)
        default_src = (r_def.stdout or "").strip() if r_def.returncode == 0 else ""
        r_list = subprocess.run([pactl, "list", "sources"], capture_output=True, text=True, timeout=3.0)
        if r_list.returncode != 0:
            return default_src, []
    except (OSError, subprocess.TimeoutExpired):
        return "", []

    sources: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    for raw_line in (r_list.stdout or "").splitlines():
        line = raw_line.strip()
        if line.startswith("Source #"):
            if cur and cur.get("name"):
                sources.append(cur)
            cur = {"id": line.split("#", 1)[1].strip(), "name": "", "desc": "", "mute": "no", "volume": ""}
            continue
        if cur is None:
            continue
        if line.startswith("Name:"):
            cur["name"] = line.split(":", 1)[1].strip()
        elif line.startswith("Description:"):
            cur["desc"] = line.split(":", 1)[1].strip()
        elif line.startswith("Mute:"):
            cur["mute"] = line.split(":", 1)[1].strip()
        elif line.startswith("Volume:") and not cur["volume"]:
            cur["volume"] = line.split(":", 1)[1].strip()
    if cur and cur.get("name"):
        sources.append(cur)
    return default_src, sources


def set_default_audio_source(query: str) -> tuple[bool, str]:
    """Set PipeWire/PulseAudio default input mic by 1-based capture index, exact name, or substring."""
    pactl = shutil.which("pactl")
    if not pactl:
        return False, "pactl not found (install pipewire-pulse / pulseaudio-utils)"
    q = (query or "").strip()
    if not q:
        return False, "usage: /voice mic <index|name>"
    _cur, all_sources = list_audio_sources()
    mics = [s for s in all_sources if not s["name"].endswith(".monitor")]
    target: dict[str, str] | None = None
    if q.isdigit():
        idx = int(q) - 1
        if 0 <= idx < len(mics):
            target = mics[idx]
    if target is None:
        q_low = q.lower()
        for src in mics or all_sources:
            if src["name"].lower() == q_low:
                target = src
                break
        if target is None:
            for src in mics or all_sources:
                if q_low in src["name"].lower() or q_low in src["desc"].lower():
                    target = src
                    break
    if target is None:
        return False, f"no capture microphone matching '{q}' (run '/voice mic' to list sources)"
    try:
        r_set = subprocess.run([pactl, "set-default-source", target["name"]], capture_output=True, text=True, timeout=3.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"pactl failed: {exc}"
    if r_set.returncode != 0:
        return False, f"pactl set-default-source failed: {(r_set.stderr or r_set.stdout).strip()[:160]}"
    desc = target["desc"] or target["name"]
    return True, f"default microphone set -> {desc} ({target['name']})"


_PW_LOCK = threading.Lock()
_PW_MODELS: dict[str, Any] = {}
_WHISPER_TAG_RE = re.compile(r"\[(?:BLANK_AUDIO|SILENCE|NOISE|MUSIC|INAUDIBLE)\]|\((?:blank audio|silence)\)", re.IGNORECASE)


def _clean_transcript_text(raw: str) -> str:
    cleaned = _WHISPER_TAG_RE.sub("", raw or "")
    cleaned = "".join(ch for ch in cleaned if ch == " " or (ord(ch) >= 32 and ord(ch) != 0xFFFD))
    return " ".join(cleaned.split()).strip()


def _is_mostly_non_latin_boxes(text: str) -> bool:
    letters = [ch for ch in (text or "") if ch.isalpha()]
    if not letters:
        return False
    non_latin = sum(1 for ch in letters if ord(ch) > 0x024F)
    return (non_latin / len(letters)) > 0.5


@contextmanager
def _suppress_c_stderr():
    """Silence C-level whisper.cpp/ggml stderr writes so they never corrupt AsyncTerminal scrollbars."""
    logging.getLogger("pywhispercpp").setLevel(logging.ERROR)
    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        try:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            saved_fd = os.dup(2)
            os.dup2(devnull_fd, 2)
        except OSError:
            saved_fd = None
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            except OSError:
                pass
            try:
                os.close(saved_fd)
            except OSError:
                pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass


def _transcribe_with_cloud_fallback(wav_p: Path) -> tuple[bool, str] | None:
    """Final tier: opt-in Cloud STT via NanoGPT with VPN/Tor guard."""
    from core.config import get_env_first
    from engine.remote import (
        normalize_online_mode,
        normalize_require_vpn,
        resolve_remote_api_key,
        resolve_remote_base_url,
        verify_vpn_guard,
    )
    from engine.stt_cloud import CloudSTT

    eff_online = normalize_online_mode(
        get_env_first("GIN_ONLINE_MODE", default="offline")
    )
    if eff_online not in ("online", "hybrid"):
        return None

    api_key = resolve_remote_api_key()
    if not api_key:
        return None

    eff_vpn = normalize_require_vpn(
        get_env_first("GIN_REQUIRE_VPN", default="mullvad")
    )
    ok_vpn, vpn_reason = verify_vpn_guard(eff_vpn)
    if not ok_vpn:
        logger.warning(
            "Cloud STT blocked by vpn-guard (%s): %s",
            eff_vpn,
            vpn_reason,
        )
        return None

    api_base = (
        get_env_first("GIN_REMOTE_URL", "NANOGPT_BASE_URL", "NANOGPT_API_BASE")
        or resolve_remote_base_url(require_vpn=eff_vpn)
    )
    model_pref = get_env_first("GIN_CLOUD_STT_MODEL", default="whisper-1") or "whisper-1"

    try:
        cloud = CloudSTT(
            api_base=api_base,
            api_key=api_key,
            require_vpn=eff_vpn,
        )
        text = cloud.transcribe(str(wav_p), model_preference=model_pref)
        if text:
            return True, text
    except Exception as exc:
        logger.error("Cloud STT fallback failed: %s", exc)
    return None

def _transcribe_with_python_whisper(w_model: str, wav_p: Path) -> tuple[bool, str] | None:
    """Optional in-process STT fallback via `pywhispercpp` or `faster_whisper` when available."""
    try:
        from pywhispercpp.model import Model as _PwModel  # type: ignore[import-not-found]

        if w_model and Path(w_model).is_file():
            lang = os.environ.get("GIN_WHISPER_LANG", "auto").strip() or "auto"
            allow_nl = os.environ.get("GIN_WHISPER_ALLOW_NON_LATIN", "").strip().lower() in ("1", "true", "yes")
            with _PW_LOCK:
                with _suppress_c_stderr():
                    mdl = _PW_MODELS.get(w_model)
                    if mdl is None:
                        mdl = _PwModel(
                            w_model,
                            print_realtime=False,
                            print_progress=False,
                            suppress_blank=True,
                            suppress_nst=True,
                            no_context=True,
                            redirect_whispercpp_logs_to=None,
                        )
                        _PW_MODELS[w_model] = mdl
                    segs = mdl.transcribe(str(wav_p), language=(None if lang == "auto" else lang))
                    raw_txt = " ".join(getattr(s, "text", "").strip() for s in segs if getattr(s, "text", "").strip())
                    txt = _clean_transcript_text(raw_txt)
                    if lang == "auto" and not allow_nl and _is_mostly_non_latin_boxes(txt):
                        segs_fb = mdl.transcribe(str(wav_p), language="en")
                        txt = _clean_transcript_text(
                            " ".join(getattr(s, "text", "").strip() for s in segs_fb if getattr(s, "text", "").strip())
                        )
            return True, txt
    except ImportError:
        pass
    except Exception as exc:
        return False, f"pywhispercpp failed: {str(exc)[:180]}"

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        fw_size = os.environ.get("GIN_FASTER_WHISPER_MODEL", "base").strip() or "base"
        lang = os.environ.get("GIN_WHISPER_LANG", "auto").strip() or "auto"
        mdl = WhisperModel(fw_size, device="cpu", compute_type="int8")
        segs, _info = mdl.transcribe(str(wav_p), language=(None if lang == "auto" else lang), vad_filter=False)
        txt = _clean_transcript_text(" ".join(getattr(s, "text", "").strip() for s in segs if getattr(s, "text", "").strip()))
        return True, txt
    except ImportError:
        return None
    except Exception as exc:
        return False, f"faster-whisper failed: {str(exc)[:180]}"


def _cloud_stt_ready() -> tuple[bool, str]:
    """True when opt-in Cloud STT is enabled, keyed, and passes vpn-guard."""
    from core.config import get_env_first
    from engine.remote import (
        normalize_online_mode,
        normalize_require_vpn,
        resolve_remote_api_key,
        verify_vpn_guard,
    )

    eff_online = normalize_online_mode(
        get_env_first("GIN_ONLINE_MODE", default="offline")
    )
    if eff_online not in ("online", "hybrid"):
        return False, "offline"
    if not resolve_remote_api_key():
        return False, "missing key"
    eff_vpn = normalize_require_vpn(
        get_env_first("GIN_REQUIRE_VPN", default="mullvad")
    )
    ok_vpn, vpn_reason = verify_vpn_guard(eff_vpn)
    if not ok_vpn:
        return False, f"vpn-guard ({eff_vpn}): {vpn_reason}"
    return True, "cloud:nanogpt"


def _preflight_whisper_backend(wh_bin: str | None, w_model: str) -> tuple[bool, str]:
    """Verify either CLI whisper or Python whisper fallback can actually execute before recording."""
    if wh_bin and os.path.basename(wh_bin) == "whisper-cli":
        try:
            probe = subprocess.run([wh_bin, "--help"], capture_output=True, text=True, timeout=4.0, env=_whisper_env())
            if probe.returncode != 0:
                err_txt = (probe.stderr or probe.stdout or "").strip()
                if "libggml.so" in err_txt or "cannot open shared object" in err_txt or "GGML_ASSERT" in err_txt:
                    py_alt = _can_import_python_whisper()
                    if py_alt:
                        return True, f"python:{py_alt}"
                    ok_c, c_info = _cloud_stt_ready()
                    if ok_c:
                        return True, c_info
                    return (
                        False,
                        "whisper-cli missing libggml.so.1 — fix with `sudo pacman -Syu ggml llama.cpp whisper-cpp` "
                        "(or install `faster-whisper` / `pywhispercpp` in .venv)",
                    )
        except (OSError, subprocess.TimeoutExpired):
            pass
    if wh_bin and (w_model or os.path.basename(wh_bin) == "whisper"):
        return True, f"cli:{os.path.basename(wh_bin)}"
    py_alt = _can_import_python_whisper()
    if py_alt:
        return True, f"python:{py_alt}"
    ok_c, c_info = _cloud_stt_ready()
    if ok_c:
        return True, c_info
    if not wh_bin:
        return False, "no local whisper CLI found (install whisper.cpp or faster-whisper)"
    return False, "no whisper model found (run `/voice setup` or set GIN_WHISPER_MODEL=~/.cache/whisper/ggml-base.bin)"


def _termux_api_app_running() -> bool:
    """True when Termux:API can answer broadcasts.

    Uses `pidof com.termux.api` as a fast path, then
    falls back to a bounded `termux-battery-status`
    probe when `pidof` returns 1 (UID isolation).
    """
    try:
        res = subprocess.run(
            ["pidof", "com.termux.api"],
            capture_output=True,
            timeout=3.0,
        )
        if res.returncode != 1:
            return True
    except (OSError, subprocess.TimeoutExpired):
        return True
    probe_bin = shutil.which("termux-battery-status")
    if not probe_bin:
        return False
    try:
        probe = subprocess.run(
            [probe_bin],
            capture_output=True,
            text=True,
            timeout=4.0,
        )
        out = (probe.stdout or "").lstrip()
        return probe.returncode == 0 and out.startswith("{")
    except (OSError, subprocess.TimeoutExpired):
        return False


def _termux_stt_available() -> tuple[bool, str]:
    """Probe whether termux-speech-to-text can actually resolve a recognizer.

    The binary existing is not enough: with no Speech Recognition engine installed,
    or with leaked dbus-daemon / broken termux-api state, the call blocks for tens
    of seconds and then fails. Detect that up front instead of hanging the REPL.
    """
    helper = shutil.which("libexec/termux-api") or None
    api_dir = os.path.join(os.environ.get("PREFIX", ""), "libexec", "termux-api")
    if os.path.exists(api_dir):
        helper = helper or api_dir
    if not helper and not os.path.exists(api_dir):
        return False, (
            "termux-api helper missing — install the Termux:API app, then `pkg install termux-api`"
        )
    # Leaked dbus-daemons wedge every Termux:API call; clear the strays first.
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=4.0)
        daemons: list[int] = []
        my_pid = os.getpid()
        for ln in (ps.stdout or "").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            if pid <= 0 or pid == my_pid:
                continue
            args_str = parts[1]
            if "termux" not in args_str:
                continue
            try:
                toks = shlex.split(args_str)
            except ValueError:
                toks = args_str.split()
            if not toks or os.path.basename(toks[0]) != "dbus-daemon":
                continue
            daemons.append(pid)
        daemons.sort()
        for extra_pid in daemons[1:]:
            try:
                os.kill(extra_pid, signal.SIGTERM)
            except OSError:
                continue
            time.sleep(0.1)
            if _pid_is_alive(extra_pid):
                try:
                    os.kill(extra_pid, signal.SIGKILL)
                except OSError:
                    pass
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    # The Termux:API app needs a live process to answer our broadcasts at all.
    # Without one, every helper call is queued and never answered, so speech
    # appears to hang until it times out -- indistinguishable from silence.
    if not _termux_api_app_running():
        return False, (
            "Termux:API app is not running - open the Termux:API app once (or run "
            "`termux-api-start`) so its bridge can answer; speech needs it alive"
        )
    # A resolvable recognizer must be advertised by the platform. There is no
    # shell-side query available (cmd/pm/am are permission-gated or absent), so
    # the only honest test is bounded invocation:
    #   - blocks waiting for speech   -> recognizer IS alive  -> ready
    #   - exits non-zero with an error -> recognizer missing  -> not ready
    #   - any other outcome           -> inconclusive        -> assume ready
    try:
        probe = subprocess.run(
            ["termux-speech-to-text"],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
    except subprocess.TimeoutExpired:
        return True, ""
    except OSError as exc:
        return False, f"termux-speech-to-text not runnable: {exc}"
    if probe.returncode != 0:
        blob = f"{probe.stdout or ''}{probe.stderr or ''}".strip().lower()
        if any(k in blob for k in ("no activity", "unable to resolve", "recognizer", "not found", "denied")):
            return False, (
                "no speech recognizer available - open Termux:API once and enable "
                "Google app / Speech Recognition in system settings, or type instead"
            )
        return False, f"termux-speech-to-text failed: {blob[:160] or f'exit {probe.returncode}'}"
    return True, ""


def _can_import_python_whisper() -> str:
    import importlib.util

    if importlib.util.find_spec("pywhispercpp") is not None:
        return "pywhispercpp"
    if importlib.util.find_spec("faster_whisper") is not None:
        return "faster_whisper"
    return ""


def _transcribe_wav_file(wh_bin: str | None, w_model: str, wav_p: Path, *, timeout: float = 60.0) -> tuple[bool, str]:
    """Run local whisper CLI (or Python pywhispercpp/faster-whisper fallback) on `wav_p` cleanly."""
    if not wh_bin:
        py_res = _transcribe_with_python_whisper(w_model, wav_p)
        if py_res is not None:
            return py_res
        cloud_res = _transcribe_with_cloud_fallback(wav_p)
        if cloud_res is not None:
            return cloud_res
        return False, "no local whisper backend found (install whisper-cli or faster-whisper)"

    w_name = os.path.basename(wh_bin)
    env = _whisper_env()
    if w_name == "whisper":
        w_cmd = [wh_bin, str(wav_p), "--model", "base", "--output_format", "txt", "--output_dir", str(wav_p.parent)]
        w_proc = subprocess.run(w_cmd, capture_output=True, text=True, timeout=timeout, env=env)
        txt_p = wav_p.with_suffix(".txt")
        transcript = txt_p.read_text(encoding="utf-8", errors="replace").strip() if txt_p.is_file() else w_proc.stdout.strip()
        txt_p.unlink(missing_ok=True)
        if w_proc.returncode != 0 and not transcript:
            py_res = _transcribe_with_python_whisper(w_model, wav_p)
            if py_res is not None:
                return py_res
            
            # P6: Final tier Cloud Fallback
            cloud_res = _transcribe_with_cloud_fallback(wav_p)
            if cloud_res is not None:
                return cloud_res
                
            return False, f"whisper failed: {(w_proc.stderr or w_proc.stdout).strip()[:200]}"
        return True, _clean_transcript_text(transcript)

    lang = os.environ.get("GIN_WHISPER_LANG", "auto").strip() or "auto"
    w_cmd = [wh_bin, "-m", w_model, "-f", str(wav_p), "--no-timestamps", "--no-prints", "-l", lang]
    w_proc = subprocess.run(w_cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if w_proc.returncode != 0:
        py_res = _transcribe_with_python_whisper(w_model, wav_p)
        if py_res is not None:
            return py_res
        
        # P6: Final tier Cloud Fallback
        cloud_res = _transcribe_with_cloud_fallback(wav_p)
        if cloud_res is not None:
            return cloud_res
            
        err_txt = (w_proc.stderr or w_proc.stdout).strip()
        if "libggml.so" in err_txt or "cannot open shared object" in err_txt or "GGML_ASSERT" in err_txt:
            return False, "whisper-cli missing libggml.so.1 — run `sudo pacman -Syu ggml llama.cpp whisper-cpp` (or install `faster-whisper`)"
        return False, f"whisper failed: {err_txt[:200]}"
    transcript = " ".join(ln.strip() for ln in w_proc.stdout.splitlines() if ln.strip())
    return True, _clean_transcript_text(transcript)


def _write_pcm_wav(wav_out: Path, pcm_data: bytes) -> None:
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_data)


def _record_raw_pcm_vad(
    rec_bin: str,
    wav_out: Path,
    *,
    max_seconds: int = 25,
    silence_seconds: float = 5.0,
    no_speech_seconds: float = 8.0,
    cwd: str | None = None,
    on_partial_pcm: Callable[[bytes], None] | None = None,
) -> tuple[bool, str]:
    """Stream 16kHz mono PCM, optionally emit rolling partial PCM chunks, and auto-stop on trailing silence."""
    r_name = os.path.basename(rec_bin)
    voice_source = os.environ.get("GIN_VOICE_SOURCE", "").strip()
    if r_name == "parecord":
        cmd = [rec_bin, "--raw", "--rate=16000", "--channels=1", "--format=s16le"]
        if voice_source:
            cmd.append(f"--device={voice_source}")
    elif r_name == "arecord":
        cmd = [rec_bin, "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1", "-"]
    elif r_name == "ffmpeg":
        cmd = [rec_bin, "-loglevel", "error", "-f", "alsa", "-i", "default", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"]
    else:
        return False, "raw-unsupported"

    chunk_bytes = 3200  # 100ms at 16kHz S16_LE mono
    max_chunks = max(10, int(max_seconds * 10)) if max_seconds and max_seconds > 0 else None
    silence_limit = max(4, int(round(silence_seconds * 10)))
    wait_limit = max(10, int(round(no_speech_seconds * 10)))

    proc = subprocess.Popen(
        cmd,
        cwd=cwd or None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )
    frames: list[bytes] = []
    baseline_rms: list[float] = []
    threshold = 42.0
    max_rms = 0.0
    saw_speech = False
    first_speech_idx = -1
    quiet_streak = 0
    last_partial_idx = 0

    try:
        assert proc.stdout is not None
        idx = 0
        while max_chunks is None or idx < max_chunks:
            chunk = proc.stdout.read(chunk_bytes)
            if not chunk:
                break
            idx += 1
            frames.append(chunk)
            rms = _pcm_rms(chunk)
            if rms > max_rms:
                max_rms = rms
            if idx < 4:
                baseline_rms.append(rms)
                if len(baseline_rms) == 4:
                    # Ignore 0.0 PipeWire wakeup frames and use 33rd-percentile noise floor
                    # so soft nighttime speech comfortably clears threshold without fan false-triggers.
                    nonzero = sorted(x for x in baseline_rms if x > 0.5)
                    ambient = nonzero[len(nonzero) // 3] if nonzero else 0.0
                    threshold = max(42.0, ambient * 1.45 + 16.0)
                continue

            if rms >= threshold:
                if not saw_speech:
                    first_speech_idx = idx
                saw_speech = True
                quiet_streak = 0
            else:
                if saw_speech:
                    quiet_streak += 1
                    if quiet_streak >= silence_limit:
                        break
                elif idx >= wait_limit:
                    break

            if (
                on_partial_pcm is not None
                and saw_speech
                and (idx - first_speech_idx) >= 8
                and (idx - last_partial_idx) >= 12
                and quiet_streak < 3
            ):
                last_partial_idx = idx
                try:
                    on_partial_pcm(b"".join(frames))
                except Exception:
                    pass
    finally:
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)

    pcm_data = b"".join(frames)
    if len(pcm_data) < chunk_bytes:
        return False, "no audio captured"
    _write_pcm_wav(wav_out, pcm_data)
    if not saw_speech:
        mic_tag = voice_source or "system default"
        return (
            False,
            f"no speech detected (peak_rms={max_rms:.0f} < thr={threshold:.0f}, mic={mic_tag}; run '/voice mic' or '/settings voice_vad off')",
        )
    return True, ""


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _new_termux_voice_m4a() -> Path:
    return Path(tempfile.gettempdir()) / f"gin_voice_{int(time.time())}_{uuid.uuid4().hex[:8]}.m4a"


def _quiet_stop_termux_mic(rec_bin: str | None) -> None:
    if not rec_bin:
        return
    try:
        subprocess.run([rec_bin, "-q"], capture_output=True, text=True, timeout=6.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def load_termux_voice_state() -> dict[str, object] | None:
    """Read persisted active Termux recording metadata if present and valid."""
    sp = Path(TERMUX_VOICE_STATE_PATH)
    if not sp.is_file():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not str(data.get("m4a_path") or "").strip():
        return None
    return data


def _write_termux_voice_state(m4a_p: Path, *, mode: str = "unlimited") -> None:
    sp = Path(TERMUX_VOICE_STATE_PATH)
    payload = {
        "pid": os.getpid(),
        "m4a_path": str(m4a_p),
        "started_at": time.time(),
        "mode": mode,
    }
    try:
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(sp)
    except OSError:
        pass


def _clear_termux_voice_state(*, match_path: Path | None = None, only_pid: int | None = None) -> None:
    global _OWNED_TERMUX_REC_PATH
    sp = Path(TERMUX_VOICE_STATE_PATH)
    if match_path is not None or only_pid is not None:
        cur = load_termux_voice_state()
        if cur is not None:
            if match_path is not None and str(cur.get("m4a_path") or "") != str(match_path):
                return
            if only_pid is not None and int(cur.get("pid") or 0) != only_pid:
                return
    try:
        sp.unlink(missing_ok=True)
    except OSError:
        pass
    if match_path is None or _OWNED_TERMUX_REC_PATH == str(match_path):
        _OWNED_TERMUX_REC_PATH = None


def _unlink_termux_pair(m4a_p: Path | None) -> None:
    if m4a_p is None:
        return
    try:
        m4a_p.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        m4a_p.with_suffix(".wav").unlink(missing_ok=True)
    except OSError:
        pass


def cleanup_stale_termux_voice_artifacts(max_age_seconds: float = 3600.0) -> int:
    """Remove orphaned `gin_voice_*.m4a/.wav` temp files older than `max_age_seconds`."""
    active_state = load_termux_voice_state()
    protected: set[str] = set()
    if active_state:
        ap = Path(str(active_state.get("m4a_path") or ""))
        protected.add(str(ap))
        protected.add(str(ap.with_suffix(".wav")))
    tmp_dir = Path(tempfile.gettempdir())
    now = time.time()
    removed = 0
    for pattern in ("gin_voice_*.m4a", "gin_voice_*.wav"):
        try:
            entries = list(tmp_dir.glob(pattern))
        except OSError:
            continue
        for fp in entries:
            if str(fp) in protected:
                continue
            try:
                if now - fp.stat().st_mtime >= max_age_seconds:
                    fp.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
    return removed


@contextmanager
def _termux_voice_op_lock():
    """Acquire non-blocking thread + POSIX flock guard for Termux mic operations."""
    if not _TERMUX_REC_THREAD_LOCK.acquire(blocking=False):
        yield False
        return
    fd: int | None = None
    locked_fd = False
    try:
        lp = Path(TERMUX_VOICE_LOCK_PATH)
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o600)
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked_fd = True
        except BlockingIOError:
            yield False
            return
        except OSError:
            if fcntl is not None and fd is not None:
                yield False
                return
        yield True
    finally:
        if fd is not None:
            if locked_fd and fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        _TERMUX_REC_THREAD_LOCK.release()


def _reconcile_termux_state_for_start(rec_bin: str) -> tuple[bool, str]:
    """Clear stale dead-PID state or report busy if another live PID holds the mic."""
    state = load_termux_voice_state()
    if not state:
        return True, ""
    pid = int(state.get("pid") or 0)
    stale_m4a = Path(str(state.get("m4a_path") or ""))
    if _pid_is_alive(pid):
        return (
            False,
            f"termux microphone already recording (pid {pid}) — run `/voice stop` or `/voice cancel` first",
        )
    _quiet_stop_termux_mic(rec_bin)
    _unlink_termux_pair(stale_m4a)
    _clear_termux_voice_state(match_path=stale_m4a)
    return True, ""


def start_termux_recording(rec_bin: str | None = None) -> tuple[bool, str | None, str]:
    """Start an unlimited Termux mic recording under lock and persist state."""
    global _OWNED_TERMUX_REC_PATH
    eff_rec = rec_bin or shutil.which("termux-microphone-record")
    if not eff_rec:
        return False, None, "termux-microphone-record not found"
    with _termux_voice_op_lock() as acquired:
        if not acquired:
            return False, None, "termux microphone busy (another /voice operation is running)"
        cleanup_stale_termux_voice_artifacts()
        ok_state, busy_msg = _reconcile_termux_state_for_start(eff_rec)
        if not ok_state:
            return False, None, busy_msg
        m4a_p = _new_termux_voice_m4a()
        try:
            proc = subprocess.run(
                [eff_rec, "-l", "0", "-r", "16000", "-c", "1", "-e", "aac", "-f", str(m4a_p)],
                capture_output=True,
                text=True,
                timeout=6.0,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            _quiet_stop_termux_mic(eff_rec)
            _unlink_termux_pair(m4a_p)
            return False, None, f"failed to start mic: {exc}"
        if proc.returncode != 0:
            _quiet_stop_termux_mic(eff_rec)
            _unlink_termux_pair(m4a_p)
            msg = (proc.stderr or proc.stdout or "").strip()[:160]
            return False, None, f"failed to start mic: {msg or f'exit {proc.returncode}'}"
        _write_termux_voice_state(m4a_p, mode="unlimited")
        _OWNED_TERMUX_REC_PATH = str(m4a_p)
        return True, str(m4a_p), ""


def cancel_termux_recording(
    m4a_path: str | Path | None = None,
    *,
    only_owned_by_current_pid: bool = False,
) -> tuple[bool, str]:
    """Best-effort stop and discard of an active Termux recording without transcribing."""
    state = load_termux_voice_state()
    if only_owned_by_current_pid:
        if state is None or int(state.get("pid") or 0) != os.getpid():
            return False, "no owned active Termux recording"
    target_str = str(m4a_path).strip() if m4a_path else str((state or {}).get("m4a_path") or "").strip()
    if not target_str:
        return False, "no active Termux recording to cancel"
    m4a_p = Path(target_str)
    rec_bin = shutil.which("termux-microphone-record")
    with _termux_voice_op_lock() as acquired:
        if not acquired:
            return False, "termux microphone busy (another /voice operation is running)"
        _quiet_stop_termux_mic(rec_bin)
        _unlink_termux_pair(m4a_p)
        _clear_termux_voice_state(match_path=m4a_p)
    return True, "cancelled active Termux recording"


def _atexit_cleanup_termux_voice() -> None:
    if _OWNED_TERMUX_REC_PATH is None:
        return
    try:
        cancel_termux_recording(_OWNED_TERMUX_REC_PATH, only_owned_by_current_pid=True)
    except Exception:
        pass


atexit.register(_atexit_cleanup_termux_voice)


def _termux_mic_pipeline_ready() -> bool:
    """True when Termux mic capture + ffmpeg + STT backend are ready."""
    stt_mode = os.environ.get("GIN_TERMUX_STT", "").strip().lower()
    if stt_mode == "android":
        return False
    t_mic = shutil.which("termux-microphone-record")
    if not (os.environ.get("TERMUX_VERSION") or t_mic):
        return False
    if not (t_mic and shutil.which("ffmpeg")):
        return False
    wh_bin = (
        shutil.which("whisper-cli")
        or shutil.which("whisper-cpp")
        or shutil.which("whisper")
    )
    ok_be, _ = _preflight_whisper_backend(wh_bin, _find_whisper_model())
    return ok_be


def _wait_termux_recording_done(
    rec_bin: str, m4a_p: Path, dur: int, started_out: str
) -> None:
    """Wait until termux-microphone-record flushes the .m4a container."""
    started = "recording started" in (started_out or "").lower()
    deadline = time.time() + dur + 4.0
    if started:
        time.sleep(dur + 0.4)
    while time.time() < deadline:
        if m4a_p.is_file() and m4a_p.stat().st_size >= 100:
            if not started:
                break
            try:
                ip = subprocess.run(
                    [rec_bin, "-i"],
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                )
                compact = "".join((ip.stdout or "").lower().split())
                if ip.returncode != 0 or '"isrecording":false' in compact:
                    break
            except (OSError, subprocess.TimeoutExpired):
                break
        time.sleep(0.25)


def native_listen(
    seconds: int | None = None,
    *,
    model_path: str = "",
    cwd: str | None = None,
    silence_seconds: float = 5.0,
    use_vad: bool | None = None,
    on_partial: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Record microphone audio (auto-stopping on trailing silence when possible) and transcribe via whisper."""
    dur = max(1, int(seconds)) if (seconds is not None and int(seconds) > 0) else 25
    termux_mic = shutil.which("termux-microphone-record")
    on_termux = bool(os.environ.get("TERMUX_VERSION") or termux_mic)
    if on_termux and termux_mic:
        rec_bin = termux_mic
    else:
        rec_bin = (
            shutil.which("parecord")
            or shutil.which("arecord")
            or shutil.which("ffmpeg")
            or shutil.which("pw-record")
            or termux_mic
        )
    termux_stt = shutil.which("termux-speech-to-text")
    wh_bin = (
        shutil.which("whisper-cli")
        or shutil.which("whisper-cpp")
        or shutil.which("whisper")
    )
    w_model = model_path or _find_whisper_model()
    ok_be, be_msg = _preflight_whisper_backend(wh_bin, w_model)
    has_desktop_rec = bool(
        shutil.which("parecord")
        or shutil.which("arecord")
        or shutil.which("pw-record")
        or shutil.which("ffmpeg")
    )
    # Bypass termux-speech-to-text when mic + ffmpeg + STT backend are ready
    # (SpeechToTextService crashes com.termux.api 0.54.1 on Android 17).
    stt_mode = os.environ.get("GIN_TERMUX_STT", "").strip().lower()
    use_termux_mic = bool(
        on_termux
        and termux_mic
        and shutil.which("ffmpeg")
        and ok_be
        and stt_mode != "android"
    )
    use_termux_stt = bool(
        termux_stt
        and not use_termux_mic
        and stt_mode != "mic"
        and (on_termux or not ok_be or not has_desktop_rec)
    )
    if use_termux_stt:
        stt_ready, stt_why = _termux_stt_available()
        if not stt_ready:
            return False, stt_why
        try:
            proc_stt = subprocess.run(
                [termux_stt],
                capture_output=True,
                text=True,
                timeout=min(dur + 5, 20),
            )
            txt = _clean_transcript_text(proc_stt.stdout or "")
            if proc_stt.returncode == 0 and txt:
                return True, txt
            if proc_stt.returncode != 0:
                err_s = (proc_stt.stderr or "").strip()[:160]
                return False, f"termux-speech-to-text failed: {err_s}"
            return False, "empty transcription (no speech detected)"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"termux speech error: {exc}"
    if not rec_bin:
        return False, "no audio recorder found (install parecord, pw-record, arecord, ffmpeg, or termux-api)"
    if not ok_be:
        return False, be_msg
    eff_wh_bin: str | None = None if be_msg.startswith("python:") else wh_bin

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_p = Path(tf.name)
    active_m4a: Path | None = None
    termux_rec_started = False
    termux_rec_done = False
    wrote_termux_state = False
    active_termux_bin: str | None = None
    last_partial = ""

    def _emit_partial_pcm(pcm_chunk: bytes) -> None:
        nonlocal last_partial
        if on_partial is None:
            return
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ptf:
            p_wav = Path(ptf.name)
        try:
            _write_pcm_wav(p_wav, pcm_chunk)
            ok_p, txt_p = _transcribe_wav_file(eff_wh_bin, w_model, p_wav, timeout=15.0)
            clean_p = (txt_p or "").strip()
            if ok_p and clean_p and clean_p != last_partial:
                last_partial = clean_p
                on_partial(clean_p)
        finally:
            p_wav.unlink(missing_ok=True)

    try:
        vad_enabled = (
            bool(use_vad)
            if use_vad is not None
            else (os.environ.get("GIN_VOICE_VAD", "1").strip().lower() not in ("0", "false", "no", "off"))
        )
        vad_ok, vad_err = (False, "raw-unsupported")
        if vad_enabled:
            vad_ok, vad_err = _record_raw_pcm_vad(
                rec_bin,
                wav_p,
                max_seconds=dur,
                silence_seconds=silence_seconds,
                cwd=cwd,
                on_partial_pcm=_emit_partial_pcm if on_partial is not None else None,
            )
            if not vad_ok and vad_err != "raw-unsupported":
                return False, vad_err

        if not vad_ok:
            r_name = os.path.basename(rec_bin)
            voice_source = os.environ.get("GIN_VOICE_SOURCE", "").strip()
            if r_name == "parecord":
                rec_cmd = ["timeout", f"{dur}s", rec_bin, "--file-format=wav", "--rate=16000", "--channels=1"]
                if voice_source:
                    rec_cmd.append(f"--device={voice_source}")
                rec_cmd.append(str(wav_p))
            elif r_name == "arecord":
                rec_cmd = [rec_bin, "-q", "-d", str(dur), "-f", "S16_LE", "-r", "16000", "-c", "1", str(wav_p)]
            elif r_name == "pw-record":
                rec_cmd = ["timeout", f"{dur}s", rec_bin, "--rate", "16000", "--channels", "1", str(wav_p)]
            elif r_name == "termux-microphone-record":
                # termux-microphone-record is fire-and-forget: it encodes AAC into
                # an .m4a container and auto-stops after -l seconds. It cannot stream
                # raw PCM, so record to .m4a then transcode to 16k mono WAV for whisper.
                with _termux_voice_op_lock() as acquired:
                    if not acquired:
                        return False, "termux microphone busy (another /voice operation is running)"
                    cleanup_stale_termux_voice_artifacts()
                    ok_state, busy_msg = _reconcile_termux_state_for_start(rec_bin)
                    if not ok_state:
                        return False, busy_msg
                    active_termux_bin = rec_bin
                    m4a_p = _new_termux_voice_m4a()
                    active_m4a = m4a_p
                    _write_termux_voice_state(m4a_p, mode="fixed")
                    wrote_termux_state = True
                    rec_cmd = [rec_bin, "-f", str(m4a_p), "-l", str(dur), "-r", "16000", "-c", "1", "-e", "aac"]
                    termux_rec_started = True
                    rec_proc = subprocess.run(rec_cmd, cwd=cwd or None, capture_output=True, text=True, timeout=dur + 5)
                    _wait_termux_recording_done(rec_bin, m4a_p, dur, rec_proc.stdout or "")
                    termux_rec_done = True
                    if not m4a_p.is_file() or m4a_p.stat().st_size < 100:
                        return False, f"audio capture failed ({(rec_proc.stderr or rec_proc.stdout or '').strip()[:160]})"
                    _ff = shutil.which("ffmpeg")
                    if not _ff:
                        return False, "ffmpeg required to transcode termux recording (pkg install ffmpeg)"
                    _conv = subprocess.run(
                        [_ff, "-y", "-loglevel", "error", "-i", str(m4a_p), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_p)],
                        capture_output=True, text=True, timeout=max(60, dur * 2),
                    )
                    m4a_p.unlink(missing_ok=True)
                    if _conv.returncode != 0 or not wav_p.is_file() or wav_p.stat().st_size < 100:
                        return False, f"audio transcode failed ({(_conv.stderr or '').strip()[:160]})"
                    _ok_w, _tr = _transcribe_wav_file(eff_wh_bin, w_model, wav_p, timeout=float(max(60, dur * 4)))
                    if not _ok_w:
                        return False, _tr
                    if not _tr:
                        return False, "empty transcription (no speech detected)"
                    return True, _tr
            else:
                rec_cmd = [rec_bin, "-y", "-f", "alsa", "-i", "default", "-t", str(dur), "-ar", "16000", "-ac", "1", str(wav_p)]

            rec_proc = subprocess.run(rec_cmd, cwd=cwd or None, capture_output=True, text=True, timeout=dur + 5)
            if not wav_p.is_file() or wav_p.stat().st_size < 100:
                return False, f"audio capture failed ({(rec_proc.stderr or '').strip()[:160]})"

        ok_w, transcript = _transcribe_wav_file(eff_wh_bin, w_model, wav_p, timeout=float(max(60, dur * 4)))
        if not ok_w:
            return False, transcript
        if not transcript:
            return False, "empty transcription (no speech detected)"
        return True, transcript
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"voice error: {exc}"
    finally:
        if termux_rec_started and not termux_rec_done:
            _quiet_stop_termux_mic(active_termux_bin)
        if active_m4a is not None:
            _unlink_termux_pair(active_m4a)
        if wrote_termux_state and active_m4a is not None:
            _clear_termux_voice_state(match_path=active_m4a)
        wav_p.unlink(missing_ok=True)


def stop_and_transcribe_termux_recording(
    m4a_path: str | Path | None = None,
    *,
    model_path: str = "",
) -> tuple[bool, str]:
    """Stop an active unlimited termux-microphone-record session and transcribe it."""
    state = load_termux_voice_state()
    target_str = str(m4a_path).strip() if m4a_path else str((state or {}).get("m4a_path") or "").strip()
    if not target_str:
        return False, "no active Termux recording to stop"
    m4a_p = Path(target_str)
    wav_p = m4a_p.with_suffix(".wav")
    rec_bin = shutil.which("termux-microphone-record")
    ff_bin = shutil.which("ffmpeg")
    with _termux_voice_op_lock() as acquired:
        if not acquired:
            return False, "termux microphone busy (another /voice operation is running)"
        try:
            if not rec_bin:
                return False, "termux-microphone-record not found"
            _quiet_stop_termux_mic(rec_bin)
            if not ff_bin:
                return False, "ffmpeg required to transcode termux recording (pkg install ffmpeg)"
            _wait_termux_recording_done(rec_bin, m4a_p, 0, "recording started")
            if not m4a_p.is_file() or m4a_p.stat().st_size < 100:
                return False, "audio capture failed (empty recording)"
            est_dur = max(30, int(m4a_p.stat().st_size / 2000))
            conv = subprocess.run(
                [ff_bin, "-y", "-loglevel", "error", "-i", str(m4a_p), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_p)],
                capture_output=True,
                text=True,
                timeout=max(60, est_dur * 2),
            )
            m4a_p.unlink(missing_ok=True)
            if conv.returncode != 0 or not wav_p.is_file() or wav_p.stat().st_size < 100:
                return False, f"audio transcode failed ({(conv.stderr or '').strip()[:160]})"
            wh_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or shutil.which("whisper")
            w_model = model_path or _find_whisper_model()
            ok_w, tr = _transcribe_wav_file(wh_bin or "", w_model, wav_p, timeout=float(max(60, est_dur * 4)))
            if not ok_w:
                return False, tr
            if not tr:
                return False, "empty transcription (no speech detected)"
            return True, tr
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"voice error: {exc}"
        finally:
            _unlink_termux_pair(m4a_p)
            _clear_termux_voice_state(match_path=m4a_p)
            cleanup_stale_termux_voice_artifacts()


def dispatch_native_media(
    stripped_line: str,
    *,
    cwd: str | None = None,
    base_url: str | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str | None:
    """Dispatch [tool] see / speak / read-aloud natively."""
    text = (stripped_line or "").strip()
    low = text.lower()
    if low.startswith("[tool] see "):
        return native_see(
            text[11:].strip(),
            cwd=cwd,
            base_url=base_url,
            online_mode=online_mode,
            require_vpn=require_vpn,
        )
    if low == "[tool] see":
        return (
            "error: usage: see <image_or_3d_path> [| fast|auto|detailed|ocr|ui|3d|diff|meta] "
            "[| zoom:face|hands|top|...] [| compare:<other>] [| question]"
        )
    if low.startswith("[tool] speak "):
        return native_speak(text[13:].strip(), cwd=cwd)
    if low.startswith("[tool] read-aloud "):
        return native_speak(text[18:].strip(), cwd=cwd)
    if low in ("[tool] speak", "[tool] read-aloud"):
        return "error: usage: speak [male:|female:] <text or @file_path>"
    return None
