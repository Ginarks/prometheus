import shutil as _shutil
import subprocess as _subprocess
import uuid as _uuid
import base64
import json
import mimetypes
import os
import urllib.request

from .files import _x

try:
    import ollama
except ImportError:
    ollama = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
DEFAULT_PROMPT = "Describe this image clearly and concisely. Extract any visible text accurately."
DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"


def _resolve_image_path(raw_path):
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        return None, "error: usage: see <image_path> [prompt]"
    p = os.path.realpath(_x(cleaned))
    if not os.path.isfile(p):
        return None, f"error: image not found: {p}"
    ext = os.path.splitext(p)[1].lower()
    if ext not in IMAGE_EXTS:
        return None, f"error: unsupported image format '{ext}' (expected {', '.join(sorted(IMAGE_EXTS))})"
    return p, None


def _parse_see_arg(arg):
    raw = (arg or "").strip()
    if not raw:
        return "", DEFAULT_PROMPT
    if raw[0] in ('"', "'"):
        quote = raw[0]
        end_q = raw.find(quote, 1)
        if end_q != -1:
            path_part = raw[1:end_q]
            prompt_part = raw[end_q + 1 :].strip()
            return path_part, (prompt_part or DEFAULT_PROMPT)
        return raw[1:], DEFAULT_PROMPT
    parts = raw.split(None, 1)
    path_part = parts[0]
    prompt_part = parts[1].strip() if len(parts) > 1 else ""
    return path_part, (prompt_part or DEFAULT_PROMPT)


def _llama_server_ready_for_vision(base_url: str) -> tuple[bool, str]:
    """Check /v1/models on llama-server (default: auto, or 1/0/off/ollama)."""
    mode = os.environ.get("GIN_LLAMA_VISION", "auto").strip().lower()
    if mode in ("0", "false", "no", "off", "ollama"):
        return False, ""
    url = base_url.rstrip("/") + "/v1/models"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gintools/1.0"})
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = data.get("data") or []
        model_id = (models[0].get("id") if models and isinstance(models[0], dict) else "") or "qwen4-vision"
        return True, model_id
    except Exception:
        return False, ""


def _prepare_bytes_or_path(img_path: str):
    prepared_img = img_path
    temp_img_path = None
    try:
        prepared_img, temp_img_path = _prepare_image_for_vision(img_path)
        if prepared_img == img_path and _PilImage is None:
            prepared_img, temp_img_path = _prepare_image_cli_fallback(img_path)
    except Exception:
        prepared_img = img_path
        temp_img_path = None
    return prepared_img, temp_img_path


def _see_via_llama_server(img_path: str, prompt: str, base_url: str, model_id: str) -> str:
    prepared_img, temp_img_path = _prepare_bytes_or_path(img_path)
    try:
        if isinstance(prepared_img, (bytes, bytearray)):
            raw_bytes = bytes(prepared_img)
            mime = "image/jpeg"
        else:
            mime = mimetypes.guess_type(prepared_img)[0] or "image/jpeg"
            with open(prepared_img, "rb") as f:
                raw_bytes = f.read()
    finally:
        if temp_img_path:
            try:
                _Path(temp_img_path).unlink(missing_ok=True)
            except Exception:
                pass
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    payload = {
        "model": model_id,
        "max_tokens": 1024,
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
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "gintools/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = data.get("choices") or []
    content = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""
    content = content.strip()
    if not content:
        return f"error: empty vision response from llama-server ({model_id})"
    return content[:2000]


_VISION_MODEL_CACHE = None


def _pick_vision_model(explicit_model=None):
    global _VISION_MODEL_CACHE
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    env_model = os.environ.get("GIN_VISION_MODEL", "").strip()
    if env_model:
        return env_model
    if _VISION_MODEL_CACHE is not None:
        return _VISION_MODEL_CACHE
    if ollama is None:
        return ""
    try:
        resp = ollama.list()
        models = [getattr(m, "model", "") for m in (getattr(resp, "models", None) or [])]
        for m in models:
            low = m.lower()
            if any(k in low for k in ("vl", "vision", "llava", "gemma3", "gemma4", "qwen2.5vl", "qwen3-vl", "qwen3vl")):
                _VISION_MODEL_CACHE = m
                return m
        picked = "huihui_ai/qwen3-vl-abliterated:4b-instruct"
        _VISION_MODEL_CACHE = picked
        return picked
    except Exception:
        return ""


import io
from pathlib import Path as _Path

try:
    from PIL import Image as _PilImage
except ImportError:
    _PilImage = None


def _vision_max_side() -> int:
    raw = os.environ.get("GIN_VISION_MAX_SIDE", "1024").strip()
    if not raw:
        return 1024
    try:
        val = int(raw)
        return max(0, val)
    except ValueError:
        return 1024


def _prepare_image_for_vision(img_path: str):
    """Resize oversized images proportionally when PIL is available.

    Returns (image_input_for_ollama, temp_file_path_or_None).
    """
    max_side = _vision_max_side()
    if _PilImage is None or max_side <= 0:
        return img_path, None

    try:
        p = _Path(img_path)
        with _PilImage.open(p) as im:
            if getattr(im, "is_animated", False):
                return img_path, None
            w, h = im.size
            if max(w, h) <= max_side:
                return img_path, None

            scale = max_side / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))

            fmt = (im.format or "PNG").upper()
            if fmt in ("JPG", "JPEG") or im.mode in ("RGBA", "LA", "P"):
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=90, optimize=True)
                return buf.getvalue(), None

            out_fmt = fmt if fmt in ("PNG", "WEBP") else "PNG"
            resized = im.resize(new_size, _PilImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format=out_fmt, optimize=True)
            return buf.getvalue(), None
    except Exception:
        return img_path, None


def _prepare_image_cli_fallback(img_path: str):
    """Resize large images proportionally via ffmpeg when PIL is unavailable.

    Returns (image_input_for_ollama, temp_file_path_or_None).
    """
    max_side = _vision_max_side()
    ffmpeg_bin = _shutil.which("ffmpeg")
    if max_side <= 0 or not ffmpeg_bin:
        return img_path, None

    tmp_dir = _Path("/tmp/gin_vision")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_file = tmp_dir / f"vis_{_uuid.uuid4().hex[:12]}.jpg"

    vf = f"scale='if(gte(iw,ih),min({max_side},iw),-2)':'if(gt(ih,iw),min({max_side},ih),-2)'"
    try:
        proc = _subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                img_path,
                "-vf",
                vf,
                "-q:v",
                "3",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0 and out_file.exists() and out_file.stat().st_size > 0:
            return str(out_file), str(out_file)
        out_file.unlink(missing_ok=True)
        return img_path, None
    except Exception:
        out_file.unlink(missing_ok=True)
        return img_path, None


def t_see(arg, model=None):
    raw_path, prompt = _parse_see_arg(arg)
    img_path, err = _resolve_image_path(raw_path)
    if err:
        return err

    llama_url = os.environ.get("GIN_LLAMA_SERVER_URL", DEFAULT_LLAMA_URL).strip() or DEFAULT_LLAMA_URL
    use_llama, llama_model = _llama_server_ready_for_vision(llama_url)
    if use_llama:
        try:
            return _see_via_llama_server(img_path, prompt, llama_url, model or llama_model)
        except Exception as e:
            if ollama is None:
                return f"error: llama-server vision failed ({e})"

    if ollama is None:
        return "error: ollama python package not installed"

    target_model = _pick_vision_model(model)
    if not target_model:
        return "error: no Ollama model available for vision (set GIN_VISION_MODEL or GIN_LLAMA_VISION=1)"

    try:
        try:
            vis_ctx = max(4096, int(os.environ.get("GIN_VISION_CTX", "8192")))
        except ValueError:
            vis_ctx = 16384
            prepared_img = img_path
        temp_img_path = None
        try:
            prepared_img, temp_img_path = _prepare_image_for_vision(img_path)
            if prepared_img == img_path and _PilImage is None:
                prepared_img, temp_img_path = _prepare_image_cli_fallback(img_path)
        except Exception:
            prepared_img = img_path
            temp_img_path = None
        try:
                res = ollama.chat(
                model=target_model,
                keep_alive=os.environ.get("GIN_VISION_KEEP_ALIVE", "5m"),
                options={"num_ctx": vis_ctx},
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [prepared_img],
                    }
                ],
            )
        finally:
            if temp_img_path:
                try:
                    _Path(temp_img_path).unlink(missing_ok=True)
                except Exception:
                    pass
        msg = getattr(res, "message", None)
        content = (getattr(msg, "content", "") if msg is not None else "") or ""
        if isinstance(res, dict):
            content = content or ((res.get("message") or {}).get("content") or "")
        content = content.strip()
        if not content:
            return f"error: empty vision response from {target_model}"
        return content[:2000]
    except Exception as e:
        return f"error: {e}"
