import os

from .files import _x

try:
    import ollama
except ImportError:
    ollama = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
DEFAULT_PROMPT = "Describe this image clearly and concisely. Extract any visible text accurately."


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
    if ollama is None:
        return "error: ollama python package not installed"

    raw_path, prompt = _parse_see_arg(arg)
    img_path, err = _resolve_image_path(raw_path)
    if err:
        return err

    target_model = _pick_vision_model(model)
    if not target_model:
        return "error: no Ollama model available for vision (set GIN_VISION_MODEL)"

    try:
        res = ollama.chat(
            model=target_model,
            keep_alive=os.environ.get("GIN_VISION_KEEP_ALIVE", "5m"),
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
