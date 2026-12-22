"""Opt-in Cloud STT client using stdlib HTTP and engine.remote VPN/Tor routing."""

from __future__ import annotations

import http.client
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any
import urllib.parse
import urllib.request
import uuid

from engine.remote import (
    DEFAULT_NANOGPT_URL,
    _Socks5HTTPSHandler,
    _parse_tor_proxy_host_port,
    _socks5_connect,
    normalize_require_vpn,
    open_remote_request,
    resolve_remote_base_url,
    verify_vpn_guard,
)

logger = logging.getLogger("prometheus.stt_cloud")
MAX_AUDIO_BYTES = 25 * 1024 * 1024


class _Socks5HTTPConnection(http.client.HTTPConnection):
    """HTTPConnection routed over local SOCKS5h (for .onion endpoints)."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        socks_host: str,
        socks_port: int,
        timeout: float = 45.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, **kwargs)
        self._socks_host = socks_host
        self._socks_port = socks_port

    def connect(self) -> None:
        eff_timeout = 45.0 if self.timeout is None else float(self.timeout)
        self.sock = _socks5_connect(
            self.host,
            int(self.port),
            self._socks_host,
            self._socks_port,
            eff_timeout,
        )


class _Socks5HTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, socks_host: str, socks_port: int) -> None:
        super().__init__()
        self._socks_host = socks_host
        self._socks_port = socks_port

    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(
            lambda host, **kw: _Socks5HTTPConnection(
                host,
                socks_host=self._socks_host,
                socks_port=self._socks_port,
                **kw,
            ),
            req,
        )


def _api_v1_url(base_url: str, suffix: str) -> str:
    clean = (base_url or DEFAULT_NANOGPT_URL).rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported STT base URL scheme: {parsed.scheme!r}")
    path = parsed.path.rstrip("/")
    host = (parsed.hostname or "").lower()
    if path.endswith("/api/v1") or path.endswith("/v1"):
        v1 = clean
    elif path.endswith("/api"):
        v1 = f"{clean}/v1"
    elif "nano-gpt.com" in host or host.endswith(".onion"):
        v1 = f"{clean}/api/v1"
    else:
        v1 = f"{clean}/v1"
    rel = suffix if suffix.startswith("/") else f"/{suffix}"
    return f"{v1}{rel}"


def _safe_filename(name: str) -> str:
    cleaned = name.replace("\\", "_").replace('"', "_").replace("\r", "").replace("\n", "")
    return cleaned or "audio.wav"


def _encode_multipart(
    audio_path: Path,
    audio_bytes: bytes,
    model: str,
) -> tuple[bytes, str]:
    boundary = f"----gintools{uuid.uuid4().hex}"
    fname = _safe_filename(audio_path.name)
    ctype = mimetypes.guess_type(fname)[0] or (
        "audio/wav" if audio_path.suffix.lower() == ".wav" else "application/octet-stream"
    )
    parts = [
        f"--{boundary}\r\n".encode("ascii"),
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        model.encode("utf-8"),
        b"\r\n",
        f"--{boundary}\r\n".encode("ascii"),
        (
            f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8"),
        audio_bytes,
        f"\r\n--{boundary}--\r\n".encode("ascii"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class CloudSTT:
    """Fallback Speech-to-Text routed through engine.remote VPN/Tor guards."""

    def __init__(
        self,
        api_base: str = "",
        api_key: str = "",
        *,
        require_vpn: str = "mullvad",
        timeout: float = 30.0,
        max_bytes: int = MAX_AUDIO_BYTES,
    ) -> None:
        self.require_vpn = normalize_require_vpn(require_vpn)
        self.api_base = (
            api_base or resolve_remote_base_url(require_vpn=self.require_vpn)
        ).rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_bytes = int(max_bytes)
        self._cached_models: list[dict[str, Any]] = []

    def _open(self, req: urllib.request.Request, *, timeout: float | None = None) -> Any:
        eff_timeout = self.timeout if timeout is None else float(timeout)
        if self.require_vpn == "tor" and req.full_url.lower().startswith("http://"):
            ok, reason = verify_vpn_guard("tor")
            if not ok:
                raise RuntimeError(f"[vpn-guard] blocked remote STT (tor): {reason}")
            sh, sp = _parse_tor_proxy_host_port()
            opener = urllib.request.build_opener(
                _Socks5HTTPHandler(sh, sp),
                _Socks5HTTPSHandler(sh, sp),
            )
            return opener.open(req, timeout=eff_timeout)
        return open_remote_request(
            req,
            timeout=eff_timeout,
            require_vpn=self.require_vpn,
        )

    def discover_models(self) -> list[dict[str, Any]]:
        """Fetch available audio models using the guarded transport."""
        try:
            url = _api_v1_url(self.api_base, "/audio-models?type=stt")
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "gintools/2.0",
                },
                method="GET",
            )
            with self._open(req, timeout=min(self.timeout, 15.0)) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = payload.get("data") if isinstance(payload, dict) else []
            if isinstance(items, list):
                self._cached_models = [
                    m for m in items if isinstance(m, dict) and isinstance(m.get("id"), str)
                ]
            return self._cached_models
        except Exception as exc:
            logger.error("Cloud STT model discovery failed: %s", exc)
            return self._cached_models

    def transcribe(
        self,
        audio_path: str | Path,
        model_preference: str = "whisper-1",
        *,
        discover: bool = True,
    ) -> str | None:
        """Transcribe `audio_path`; returns stripped text or None on failure."""
        p = Path(audio_path)
        if not p.is_file():
            logger.error("Cloud STT audio file not found: %s", p)
            return None
        size = p.stat().st_size
        if size <= 0 or size > self.max_bytes:
            logger.error("Cloud STT invalid audio size: %d bytes", size)
            return None

        with p.open("rb") as fh:
            audio_bytes = fh.read()

        models = (
            self.discover_models()
            if (discover and not self._cached_models)
            else self._cached_models
        )
        model = model_preference
        if models:
            model = next(
                (m["id"] for m in models if m["id"] == model_preference),
                models[0]["id"],
            )

        try:
            url = _api_v1_url(self.api_base, "/audio/transcriptions")
            body, content_type = _encode_multipart(p, audio_bytes, model)
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": content_type,
                    "User-Agent": "gintools/2.0",
                },
                method="POST",
            )
            with self._open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                hdrs = getattr(resp, "headers", None)
                ctype = (hdrs.get("Content-Type") or "").lower() if hdrs else ""
            if "text/plain" in ctype:
                return raw.strip() or None
            payload = json.loads(raw)
            text = payload.get("text") if isinstance(payload, dict) else None
            return text.strip() if isinstance(text, str) and text.strip() else None
        except Exception as exc:
            logger.error("Cloud STT transcription failed: %s", exc)
            return None
