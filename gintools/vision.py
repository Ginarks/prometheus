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
    """Check /v1/models on llama-server if requested via env."""
    use_llama = os.environ.get("GIN_LLAMA_VISION", "").strip().lower() in ("1", "true", "yes", "on")
    if not use_llama:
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


def _see_via_llama_server(img_path: str, prompt: str, base_url: str, model_id: str) -> str:
    mime = mimetypes.guess_type(img_path)[0] or "image/png"
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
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
            vis_ctx = max(4096, int(os.environ.get("GIN_VISION_CTX", "16384")))
        except ValueError:
            vis_ctx = 16384
        res = ollama.chat(
            model=target_model,
            keep_alive=os.environ.get("GIN_VISION_KEEP_ALIVE", "5m"),
            options={"num_ctx": vis_ctx},
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_path],
                }
            ],
        )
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
