"""Opt-in remote/hybrid OpenAI-compatible routing, NanoGPT catalog, SOCKS5h Tor tunnel, and fail-closed VPN guard."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import ssl
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

from core.config import get_env_first
from core.state import DATA_DIR

REMOTE_MODELS_CACHE_PATH = DATA_DIR / "remote_models_cache.json"
ONLINE_SOFT_CTX_CAP = 96_000
MIN_ONLINE_CTX_FLOOR = 16_384
MAX_ONLINE_CTX_CEILING = 262_144

VALID_ONLINE_MODES: tuple[str, ...] = ("offline", "hybrid", "online")
VALID_REQUIRE_VPN: tuple[str, ...] = ("mullvad", "tor", "off")
VALID_REMOTE_PROVIDERS: tuple[str, ...] = ("nanogpt", "custom")
VALID_REMOTE_LANES: tuple[str, ...] = ("coding", "uncensored", "tee")
VALID_REMOTE_MEMORY: tuple[str, ...] = ("tee", "strip", "allow")

# Routing targets
NANOGPT_CLEANET_BASE = "https://api.nano-gpt.com/api/v1"
NANOGPT_TOR_BASE = "http://nanogpt5wwal7shnauuilouj3gaewmk7lskqxdmxlbfz5ho4tdqeh2id.onion/api/v1"
NANOGPT_BALANCE_URL = "https://nano-gpt.com/api/check-balance"
NANOGPT_SUBSCRIPTION_USAGE_URL = "https://api.nano-gpt.com/api/subscription/v1/usage"

DEFAULT_NANOGPT_URL = NANOGPT_CLEANET_BASE
DEFAULT_NANOGPT_BALANCE_URL = NANOGPT_BALANCE_URL
DEFAULT_REMOTE_VISION_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
DEFAULT_REMOTE_IMAGE_MODEL = "hidream"
DEFAULT_ROTATE_COUNTRIES: tuple[str, ...] = ("ch", "se", "nl", "de", "no", "is")
_LAST_VPN_ROTATE_TS: float = 0.0

# Default remote model recommendations by (lane, tier); easily overridden via env, /online, or /settings.
DEFAULT_LANE_MODELS: dict[str, dict[str, str]] = {
    "coding": {
        "xs": "deepseek/deepseek-chat",
        "caveman": "deepseek/deepseek-chat",
        "xl": "deepseek/deepseek-reasoner",
    },
    "uncensored": {
        "xs": "deepseek-v4.1-flash-uncensored",
        "caveman": "deepseek-v4.1-flash-uncensored",
        "xl": "glm-5.3-uncensored",
    },
    "tee": {
        "xs": "TEE/deepseek-v4.1-flash",
        "caveman": "TEE/qwen3.8-27b",
        "xl": "TEE/llama3-3-70b",
    },
}

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\bsk-(?:nano-|proj-|live-|ant-)?[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(
            r"(?im)\b(GIN_REMOTE_API_KEY|NANOGPT_API_KEY|OPENAI_API_KEY|BRAVE_API_KEY|HF_TOKEN|rpc-login)\s*=\s*[^\s'\";]+"
        ),
        r"\1=[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)(authorization:\s*bearer\s+)[A-Za-z0-9._-]{12,}"),
        r"\1[REDACTED_TOKEN]",
    ),
)


_MEMORY_SECTION_RE = re.compile(
    r"(?:^|\n{1,2})# ("
    r"memory\.md \(reference excerpt\)|"
    r"recalled memories \(FTS5\)|"
    r"known failure patterns|"
    r"fix suggestions for recurring failures|"
    r"tool analytics"
    r")\n[\s\S]*?(?=\n# |\Z)"
)

_STATE_CARD_MEMORY_RE = re.compile(
    r"(?:^|\n{1,2})(?:Recalled Memories:|Verified Past Fixes:)\n[\s\S]*?(?=\n\n|\Z)"
)


def normalize_remote_memory(value: str | None) -> str:
    norm = (value or "tee").strip().lower()
    if norm in ("auto", "enclave"):
        return "tee"
    if norm in ("redact", "hide", "local", "off", "0", "false"):
        return "strip"
    if norm in ("send", "on", "1", "true"):
        return "allow"
    return norm if norm in VALID_REMOTE_MEMORY else "tee"


def should_strip_remote_memories(remote_memory: str | None, model_id: str | None) -> bool:
    """Return True when long-term local memories must be stripped for `model_id`."""
    mode = normalize_remote_memory(remote_memory)
    if mode == "strip":
        return True
    if mode == "allow":
        return False
    return not str(model_id or "").strip().lower().startswith("tee/")


def normalize_online_mode(value: str | None) -> str:
    norm = (value or "offline").strip().lower()
    if norm in ("local", "off", "0", "false", "disabled"):
        return "offline"
    if norm in ("auto", "hyb"):
        return "hybrid"
    return norm if norm in VALID_ONLINE_MODES else "offline"


def normalize_require_vpn(value: str | None) -> str:
    norm = (value or "mullvad").strip().lower()
    if norm in ("none", "0", "false", "disabled"):
        return "off"
    if norm in ("socks", "socks5", "socks5h", "onion"):
        return "tor"
    return norm if norm in VALID_REQUIRE_VPN else "mullvad"


def normalize_remote_provider(value: str | None) -> str:
    norm = (value or "nanogpt").strip().lower()
    return norm if norm in VALID_REMOTE_PROVIDERS else "nanogpt"


def normalize_remote_lane(value: str | None) -> str:
    norm = (value or "coding").strip().lower()
    if norm in ("code", "coder"):
        return "coding"
    if norm in ("abliterated", "heretic", "unfiltered"):
        return "uncensored"
    return norm if norm in VALID_REMOTE_LANES else "coding"


@dataclass(frozen=True, slots=True)
class RemoteTarget:
    """Resolved inference destination for a single routed LLM step."""

    is_remote: bool
    base_url: str
    model_id: str
    api_key: str = ""
    require_vpn: str = "off"
    provider: str = "local"
    reason: str = ""


def _parse_tor_proxy_host_port() -> tuple[str, int]:
    raw = get_env_first("GIN_REMOTE_TOR_PROXY", "GIN_WEB_PROXY", default="socks5h://127.0.0.1:9050")
    cleaned = re.sub(r"^(?:socks5h?|tor)://", "", raw.strip(), flags=re.IGNORECASE)
    if ":" in cleaned:
        host_p, port_s = cleaned.rsplit(":", 1)
        try:
            return host_p.strip() or "127.0.0.1", max(1, min(65535, int(port_s.strip())))
        except ValueError:
            pass
    return cleaned or "127.0.0.1", 9050


def is_termux() -> bool:
    """Return True when running inside Android Termux."""
    return bool(os.environ.get("TERMUX_VERSION", "").strip() or "com.termux" in os.environ.get("PREFIX", ""))


def check_android_vpn_interface() -> tuple[bool, str]:
    """Detect an active Android VPN tunnel interface (`tun*`, `wg*`, `ppp*`) for Termux."""
    route_p = Path("/proc/net/route")
    if route_p.is_file():
        try:
            for line in route_p.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
                iface = line.split("\t", 1)[0].strip()
                if re.match(r"^(?:tun|wg|ppp)\d+$", iface):
                    return True, f"Android VPN interface active ({iface})"
        except OSError:
            pass
    ip_bin = shutil.which("ip")
    if ip_bin:
        try:
            proc = subprocess.run([ip_bin, "-o", "link", "show", "up"], capture_output=True, text=True, timeout=2.0)
            for line in (proc.stdout or "").splitlines():
                m = re.match(r"^\d+:\s+([a-z0-9._-]+)(?:@|\:)", line.strip())
                if m and re.match(r"^(?:tun|wg|ppp)\d+$", m.group(1)):
                    return True, f"Android VPN interface active ({m.group(1)})"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return False, "no active Android VPN interface (connect Mullvad app or use `/online vpn tor` with Orbot)"


def check_mullvad_status(*, timeout: float = 3.0) -> tuple[bool, str]:
    """Verify Mullvad CLI (desktop) or Android VPN interface (`tun`/`wg` on Termux) is active."""
    mullvad_bin = shutil.which("mullvad")
    if not mullvad_bin:
        if is_termux():
            return check_android_vpn_interface()
        return False, "mullvad CLI not found in PATH"
    try:
        proc = subprocess.run(
            [mullvad_bin, "status"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"mullvad status error: {exc}"
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    low = out.lower()
    compact = " ".join(ln.strip() for ln in out.splitlines() if ln.strip())
    if proc.returncode != 0:
        return False, f"mullvad status failed: {compact[:120]}"
    if "connected" in low and "disconnected" not in low and "blocked" not in low and "error" not in low:
        return True, (out.splitlines()[0].strip() if out else "Connected")
    return False, (compact[:120] if compact else "Mullvad not connected")


def get_mullvad_relay_country(*, timeout: float = 3.0) -> tuple[str, str]:
    """Return `(relay_name, country_code)` parsed from `mullvad status`."""
    mullvad_bin = shutil.which("mullvad")
    if not mullvad_bin:
        return "", ""
    try:
        proc = subprocess.run([mullvad_bin, "status"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return "", ""
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"(?im)^\s*Relay:\s*([a-z0-9-]+)", out)
    relay = m.group(1).strip().lower() if m else ""
    country = relay.split("-", 1)[0] if "-" in relay else ""
    return relay, country


def rotate_mullvad_relay(countries: list[str] | tuple[str, ...] | None = None, *, timeout: float = 15.0) -> tuple[bool, str]:
    """Switch Mullvad to a fresh country/relay from `countries` (or GIN_VPN_ROTATE_COUNTRIES) and reconnect."""
    global _LAST_VPN_ROTATE_TS
    mullvad_bin = shutil.which("mullvad")
    if not mullvad_bin:
        return False, "mullvad CLI not found in PATH"

    raw_pool = list(countries or [])
    if not raw_pool:
        env_c = get_env_first("GIN_VPN_ROTATE_COUNTRIES")
        if env_c:
            raw_pool = [c.strip().lower() for c in re.split(r"[\s,;]+", env_c) if c.strip()]
    pool = [c.lower() for c in (raw_pool or DEFAULT_ROTATE_COUNTRIES) if re.fullmatch(r"[a-z]{2,3}", c.lower())]
    if not pool:
        pool = list(DEFAULT_ROTATE_COUNTRIES)

    cur_relay, cur_country = get_mullvad_relay_country(timeout=3.0)
    if "any" in pool:
        target_loc = "any"
    else:
        alts = [c for c in pool if c != cur_country]
        target_loc = random.choice(alts or pool)

    try:
        p_set = subprocess.run(
            [mullvad_bin, "relay", "set", "location", target_loc],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if p_set.returncode != 0:
            err = (p_set.stderr or p_set.stdout or f"exit {p_set.returncode}").strip()
            return False, f"relay set {target_loc} failed: {err[:140]}"
        subprocess.run([mullvad_bin, "reconnect", "--wait"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"mullvad rotate error: {exc}"

    ok, st_msg = check_mullvad_status(timeout=3.0)
    new_relay, _new_c = get_mullvad_relay_country(timeout=3.0)
    if ok:
        _LAST_VPN_ROTATE_TS = time.monotonic()
        relay_lbl = new_relay or target_loc
        prev_bit = f" (was {cur_relay})" if cur_relay and cur_relay != new_relay else ""
        return True, f"rotated -> {relay_lbl} [{st_msg}]{prev_bit}"
    return False, f"rotate {target_loc} failed ({st_msg})"


def maybe_autorotate_vpn(
    require_vpn: str,
    *,
    autorotate: bool = False,
    interval_minutes: int = 0,
    on_stall: bool = False,
) -> tuple[bool, str]:
    """Rotate Mullvad relay automatically on stall or idle interval when enabled (no-op otherwise)."""
    global _LAST_VPN_ROTATE_TS
    if normalize_require_vpn(require_vpn) != "mullvad" or not autorotate:
        return False, ""
    now = time.monotonic()
    if _LAST_VPN_ROTATE_TS <= 0.0:
        _LAST_VPN_ROTATE_TS = now
    if on_stall:
        if (now - _LAST_VPN_ROTATE_TS) < 15.0:
            return False, ""
        return rotate_mullvad_relay()
    mins = max(0, int(interval_minutes or 0))
    if mins > 0 and (now - _LAST_VPN_ROTATE_TS) >= (mins * 60.0):
        return rotate_mullvad_relay()
    return False, ""


def check_tor_socks(host: str | None = None, port: int | None = None, *, timeout: float = 2.0) -> tuple[bool, str]:
    """Verify local Tor SOCKS5 proxy accepts SOCKS5 no-auth handshake."""
    h, p = _parse_tor_proxy_host_port()
    eff_host = host or h
    eff_port = int(port or p)
    try:
        with socket.create_connection((eff_host, eff_port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(b"\x05\x01\x00")
            reply = sock.recv(2)
            if len(reply) == 2 and reply[0] == 0x05 and reply[1] == 0x00:
                return True, f"tor socks5://{eff_host}:{eff_port} ready"
            return False, f"unexpected SOCKS5 handshake at {eff_host}:{eff_port}"
    except OSError as exc:
        return False, f"Tor SOCKS5 unreachable at {eff_host}:{eff_port} ({exc})"


def verify_vpn_guard(require_vpn: str) -> tuple[bool, str]:
    """Enforce fail-closed privacy check before any remote LLM request leaves host."""
    mode = normalize_require_vpn(require_vpn)
    if mode == "off":
        return True, "vpn-guard=off"
    if mode == "mullvad":
        return check_mullvad_status()
    if mode == "tor":
        return check_tor_socks()
    return False, f"unknown require_vpn mode: {mode}"


def _socks5_connect(target_host: str, target_port: int, socks_host: str, socks_port: int, timeout: float) -> socket.socket:
    """Open a TCP tunnel through a local SOCKS5h proxy (domain resolved inside Tor)."""
    sock = socket.create_connection((socks_host, socks_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(b"\x05\x01\x00")
        greeting = sock.recv(2)
        if greeting != b"\x05\x00":
            raise OSError(f"SOCKS5 auth failed: {greeting!r}")
        host_b = target_host.encode("utf-8")
        if len(host_b) > 255:
            raise OSError("target hostname exceeds 255 bytes for SOCKS5")
        req = b"\x05\x01\x00\x03" + bytes([len(host_b)]) + host_b + target_port.to_bytes(2, "big")
        sock.sendall(req)
        hdr = sock.recv(4)
        if len(hdr) < 4 or hdr[0] != 0x05 or hdr[1] != 0x00:
            code = hdr[1] if len(hdr) >= 2 else -1
            raise OSError(f"SOCKS5 connect rejected (status={code})")
        atyp = hdr[3]
        if atyp == 0x01:
            sock.recv(4)
        elif atyp == 0x03:
            alen_b = sock.recv(1)
            if alen_b:
                sock.recv(alen_b[0])
        elif atyp == 0x04:
            sock.recv(16)
        sock.recv(2)
        return sock
    except Exception:
        sock.close()
        raise


class _Socks5HTTPConnection(http.client.HTTPConnection):
    """HTTPConnection routed transparently over SOCKS5h."""

    def __init__(self, host: str, port: int | None = None, *, socks_host: str, socks_port: int, **kwargs: Any) -> None:
        super().__init__(host, port=port, **kwargs)
        self._socks_host = socks_host
        self._socks_port = socks_port

    def connect(self) -> None:
        eff_timeout = float(self.timeout) if isinstance(self.timeout, (int, float)) else 30.0
        self.sock = _socks5_connect(
            self.host,
            int(self.port or 80),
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


class _Socks5HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection routed transparently over SOCKS5h + verified TLS."""

    def __init__(self, host: str, port: int | None = None, *, socks_host: str, socks_port: int, **kwargs: Any) -> None:
        super().__init__(host, port=port, **kwargs)
        self._socks_host = socks_host
        self._socks_port = socks_port

    def connect(self) -> None:
        raw_sock = _socks5_connect(
            self.host,
            int(self.port or 443),
            self._socks_host,
            self._socks_port,
            float(self.timeout or 30.0),
        )
        ctx = self._context if hasattr(self, "_context") and self._context is not None else ssl.create_default_context()
        self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)


class _Socks5HTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, socks_host: str, socks_port: int) -> None:
        super().__init__()
        self._socks_host = socks_host
        self._socks_port = socks_port

    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(
            lambda host, **kw: _Socks5HTTPSConnection(
                host,
                socks_host=self._socks_host,
                socks_port=self._socks_port,
                **kw,
            ),
            req,
        )


def open_remote_request(
    req: urllib.request.Request,
    *,
    timeout: float = 45.0,
    require_vpn: str = "off",
) -> Any:
    """Enforce `require_vpn` guard and open `req` (tunneling over SOCKS5h when `tor`)."""
    vpn_mode = normalize_require_vpn(require_vpn)
    ok, reason = verify_vpn_guard(vpn_mode)
    if not ok:
        raise RuntimeError(f"[vpn-guard] blocked remote request ({vpn_mode}): {reason}")
    if vpn_mode == "tor":
        sh, sp = _parse_tor_proxy_host_port()
        opener = urllib.request.build_opener(
            _Socks5HTTPHandler(sh, sp),
            _Socks5HTTPSHandler(sh, sp),
        )
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _scrub_remote_text(text: str, *, strip_memories: bool) -> tuple[str, int]:
    """Redact credential strings and optional persistent memory blocks from one prompt text chunk."""
    count_total = 0
    out = text
    if strip_memories:
        out, m_cnt = _MEMORY_SECTION_RE.subn("", out)
        out, s_cnt = _STATE_CARD_MEMORY_RE.subn("", out)
        m_cnt += s_cnt
        count_total += m_cnt
        out = out.strip() if m_cnt else out
    for pat, repl in _SECRET_PATTERNS:
        out, cnt = pat.subn(repl, out)
        count_total += cnt
    return out, count_total


def sanitize_messages_for_remote(
    messages: list[dict[str, Any]],
    *,
    strip_memories: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Redact credentials, private keys, and reorder for prompt caching (static-first)."""
    redactions = 0
    static_blocks: list[dict[str, Any]] = []
    dynamic_blocks: list[dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            dynamic_blocks.append(msg)
            continue
        item = dict(msg)
        content = item.get("content")
        
        # Sanitize content
        if isinstance(content, str):
            new_text, cnt = _scrub_remote_text(content, strip_memories=strip_memories)
            redactions += cnt
            item["content"] = new_text
        elif isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    p_txt, cnt = _scrub_remote_text(part["text"], strip_memories=strip_memories)
                    redactions += cnt
                    p_copy = dict(part)
                    p_copy["text"] = p_txt
                    new_parts.append(p_copy)
                else:
                    new_parts.append(part)
            item["content"] = new_parts

        # Prompt Caching Heuristic: System, Repo Maps, and File Trees are static
        role = item.get("role", "user")
        text_content = ""
        if isinstance(item.get("content"), str):
            text_content = item["content"]
        elif isinstance(item.get("content"), list):
            text_content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in item["content"])

        is_static = (
            role == "system" or 
            ("Repo Map" in text_content or "File Tree" in text_content)
        )
        # Dynamic overrides
        if is_static and ("tool result:" in text_content or "timestamp" in text_content):
            is_static = False

        if is_static:
            static_blocks.append(item)
        else:
            dynamic_blocks.append(item)

    return static_blocks + dynamic_blocks, redactions


def resolve_remote_base_url(provider: str = "nanogpt", require_vpn: str | None = None) -> str:
    env_url = get_env_first("GIN_REMOTE_URL", "NANOGPT_BASE_URL")
    if env_url:
        return env_url.rstrip("/")
    if normalize_remote_provider(provider) == "nanogpt":
        if (require_vpn or "").strip().lower() == "tor":
            return "http://nanogpt5wwal7shnauuilouj3gaewmk7lskqxdmxlbfz5ho4tdqeh2id.onion/api/v1"
        return DEFAULT_NANOGPT_URL
    return DEFAULT_NANOGPT_URL


def resolve_remote_api_key() -> str:
    return get_env_first("GIN_REMOTE_API_KEY", "NANOGPT_API_KEY", "OPENAI_API_KEY")


def resolve_remote_model_id(
    tier: str,
    *,
    lane: str = "coding",
    model_override: str = "",
    is_swarm: bool = False,
    swarm_model_override: str = "",
) -> str:
    """Resolve canonical remote model ID from override -> env tier var -> lane default."""
    eff_lane = normalize_remote_lane(lane)
    if is_swarm:
        if swarm_model_override and swarm_model_override.strip():
            return swarm_model_override.strip()
        swarm_env = get_env_first("GIN_REMOTE_MODEL_SWARM", "GIN_REMOTE_MODEL_XS", "GIN_REMOTE_MODEL_FAST")
        if swarm_env:
            return swarm_env
        return DEFAULT_LANE_MODELS.get(eff_lane, DEFAULT_LANE_MODELS["coding"]).get(
            "xs",
            "deepseek/deepseek-chat",
        )
    if model_override and model_override.strip():
        return model_override.strip()
    norm_tier = tier if tier in ("xs", "caveman", "xl") else "xl"
    tier_env = {
        "xs": ("GIN_REMOTE_MODEL_XS", "GIN_REMOTE_MODEL_FAST", "GIN_REMOTE_MODEL"),
        "caveman": ("GIN_REMOTE_MODEL_CAVEMAN", "GIN_REMOTE_MODEL_BALANCED", "GIN_REMOTE_MODEL"),
        "xl": ("GIN_REMOTE_MODEL_XL", "GIN_REMOTE_MODEL_BEST", "GIN_REMOTE_MODEL"),
    }[norm_tier]
    from_env = get_env_first(*tier_env)
    if from_env:
        return from_env
    return DEFAULT_LANE_MODELS.get(eff_lane, DEFAULT_LANE_MODELS["coding"]).get(
        norm_tier,
        "deepseek/deepseek-chat",
    )


def should_use_remote_swarm_workers(
    online_mode: str = "offline",
    *,
    hybrid_swarm: bool = True,
) -> bool:
    """Return True when swarm workers should burst concurrently onto remote endpoints."""
    mode = normalize_online_mode(online_mode)
    if mode == "online":
        return True
    if mode == "hybrid" and hybrid_swarm:
        return bool(resolve_remote_api_key())
    return False


def resolve_remote_target(
    tier: str,
    *,
    online_mode: str = "offline",
    require_vpn: str = "mullvad",
    provider: str = "nanogpt",
    lane: str = "coding",
    remote_model_override: str = "",
    force_remote: bool = False,
    is_swarm: bool = False,
    hybrid_swarm: bool = True,
    swarm_model_override: str = "",
) -> RemoteTarget | None:
    """Return `RemoteTarget` if this tier should route remotely, else `None` (stay local)."""
    mode = normalize_online_mode(online_mode)
    if mode == "offline" and not force_remote:
        return None
    norm_tier = tier if tier in ("xs", "caveman", "xl") else "caveman"
    swarm_burst = bool(is_swarm and hybrid_swarm and mode == "hybrid" and resolve_remote_api_key())
    if mode == "hybrid" and not force_remote and not swarm_burst:
        # Hybrid keeps `xs` and normal `caveman` steps local ($0); `xl` & Swarm bursts go remote.
        if norm_tier != "xl":
            return None

    eff_vpn = normalize_require_vpn(require_vpn)
    api_key = resolve_remote_api_key()
    base_url = resolve_remote_base_url(provider, require_vpn=eff_vpn)
    model_id = resolve_remote_model_id(
        norm_tier,
        lane=lane,
        model_override=remote_model_override,
        is_swarm=is_swarm,
        swarm_model_override=swarm_model_override,
    )
    route_tag = "swarm" if is_swarm else norm_tier
    return RemoteTarget(
        is_remote=True,
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        require_vpn=eff_vpn,
        provider=normalize_remote_provider(provider),
        reason=f"{mode}:{route_tag}->{model_id}",
    )


DEFAULT_SUGGESTED_MODELS: tuple[str, ...] = (
    "TEE/deepseek-v4.1-flash",
    "TEE/qwen3.8-27b",
    "TEE/llama3-3-70b",
    "TEE/qwen-2.5-7b-instruct",
    "deepseek/deepseek-reasoner",
    "deepseek/deepseek-chat",
    "deepseek-v4.1-flash-uncensored",
    "glm-5.3-uncensored",
    "qwen/qwen3-coder-plus",
)


def parse_balance_usd(data: dict[str, Any] | None) -> float | None:
    """Extract USD numeric balance from NanoGPT /check-balance response dictionary."""
    if not isinstance(data, dict):
        return None
    for key in ("usd_balance", "balance", "usd", "remaining_balance", "remaining", "credit"):
        val = data.get(key)
        if val is not None:
            try:
                return max(0.0, float(val))
            except (TypeError, ValueError):
                continue
    return None


def recommend_remote_swarm_workers(
    balance_usd: float | None,
    *,
    pending_steps: int = 1,
    max_wave_width: int = 1,
) -> tuple[int, str]:
    """Size concurrent remote HTTP Swarm soldiers dynamically from DAG wave width and USD budget."""
    need = max(1, min(8, int(max_wave_width or pending_steps or 1)))
    if balance_usd is None:
        cap = 4
        b_tag = "budget=unknown"
    elif balance_usd < 0.25:
        cap = 1
        b_tag = f"budget=${balance_usd:.2f} (low)"
    elif balance_usd < 1.0:
        cap = 3
        b_tag = f"budget=${balance_usd:.2f}"
    elif balance_usd < 3.0:
        cap = 4
        b_tag = f"budget=${balance_usd:.2f}"
    elif balance_usd < 10.0:
        cap = 6
        b_tag = f"budget=${balance_usd:.2f}"
    else:
        cap = 8
        b_tag = f"budget=${balance_usd:.2f}"
    workers = max(1, min(need, cap))
    return workers, f"{b_tag}, wave_need={need} -> {workers}"


def save_cached_remote_models(items: list[dict[str, Any]], *, cache_path: Path | None = None) -> None:
    """Persist fetched remote model snapshots locally to avoid blocking startup and support offline/Tor access."""
    if not items:
        return
    target = cache_path if cache_path is not None else REMOTE_MODELS_CACHE_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        # Store the full metadata snapshot, not just IDs
        tmp.write_text(json.dumps({"models": items}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
    except OSError:
        pass


def load_cached_remote_models(*, cache_path: Path | None = None) -> list[dict[str, Any]]:
    """Load cached remote model metadata entries cleanly without network I/O."""
    target = cache_path if cache_path is not None else REMOTE_MODELS_CACHE_PATH
    if not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    if not (isinstance(raw, dict) and isinstance(raw.get("models"), list)):
        return []
    entries: list[dict[str, Any]] = []
    for item in raw["models"]:
        if isinstance(item, dict) and str(item.get("id") or item.get("model") or "").strip():
            entries.append(dict(item))
        elif isinstance(item, str) and item.strip():
            entries.append({"id": item.strip(), "context_length": 0})
    return entries


def list_known_remote_models(*, cache_path: Path | None = None) -> list[str]:
    """Return cached live remote model IDs merged cleanly with curated defaults."""
    cached = [
        str(it.get("id") or it.get("model") or "").strip()
        for it in load_cached_remote_models(cache_path=cache_path)
    ]
    return list(dict.fromkeys([c for c in cached if c] + list(DEFAULT_SUGGESTED_MODELS)))


def lookup_remote_model_context_length(
    model_id: str,
    *,
    cache_path: Path | None = None,
) -> int:
    """Return cached `context_length` for `model_id` (case-insensitive / suffix match), or 0 if unknown."""
    target = (model_id or "").strip().lower()
    if not target:
        return 0
    entries = load_cached_remote_models(cache_path=cache_path)
    for item in entries:
        mid = str(item.get("id") or item.get("model") or "").strip().lower()
        if mid == target:
            try:
                return max(0, int(item.get("context_length") or item.get("max_context") or 0))
            except (TypeError, ValueError):
                return 0
    tail = target.rsplit("/", 1)[-1]
    for item in entries:
        mid = str(item.get("id") or item.get("model") or "").strip().lower()
        if mid.rsplit("/", 1)[-1] == tail:
            try:
                return max(0, int(item.get("context_length") or item.get("max_context") or 0))
            except (TypeError, ValueError):
                return 0
    return 0


def compute_effective_ctx_limit(
    *,
    local_ctx: int,
    online_mode: str = "offline",
    lane: str = "coding",
    remote_model: str = "",
    online_ctx_cap: int = ONLINE_SOFT_CTX_CAP,
    cache_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Compute effective prompt context budget based on route mode and cached model `context_length`.

    - `offline`: pinned to `local_ctx`.
    - `hybrid`: stays local-safe (`min(local_ctx, model_ctx)` when known smaller) so xs/caveman fallback cannot overflow.
    - `online`: scales cleanly up to `min(model_ctx, online_ctx_cap)` when remote `context_length` exceeds `local_ctx`.
    """
    base_local = max(4096, int(local_ctx or 32768))
    mode = normalize_online_mode(online_mode)
    if mode == "offline":
        return base_local, {"source": "local", "model_id": "", "model_ctx": 0, "cap": 0}

    eff_model = resolve_remote_model_id("xl", lane=lane, model_override=remote_model)
    model_ctx = lookup_remote_model_context_length(eff_model, cache_path=cache_path)
    if mode == "hybrid":
        eff = min(base_local, model_ctx) if (0 < model_ctx < base_local) else base_local
        return eff, {"source": "hybrid_local_safe", "model_id": eff_model, "model_ctx": model_ctx, "cap": base_local}

    cap = max(base_local, min(MAX_ONLINE_CTX_CEILING, int(online_ctx_cap or ONLINE_SOFT_CTX_CAP)))
    if model_ctx > base_local:
        eff = min(model_ctx, cap)
        src = "remote_capped" if model_ctx > cap else "remote_model"
        return eff, {"source": src, "model_id": eff_model, "model_ctx": model_ctx, "cap": cap}
    if 0 < model_ctx < base_local:
        return model_ctx, {"source": "remote_model", "model_id": eff_model, "model_ctx": model_ctx, "cap": cap}
    return base_local, {"source": "local_fallback", "model_id": eff_model, "model_ctx": model_ctx, "cap": cap}


def resolve_session_ctx_limit(
    session: Any,
    *,
    cache_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Resolve effective `(ctx_limit, meta)` for an active `ReplSession` or test stub."""
    from engine.chat_client import get_llama_ctx

    local_ctx = getattr(getattr(session, "router", None), "ctx_limit", 0) or get_llama_ctx()
    return compute_effective_ctx_limit(
        local_ctx=int(local_ctx),
        online_mode=str(getattr(session, "online_mode", "offline") or "offline"),
        lane=str(getattr(session, "remote_lane", "coding") or "coding"),
        remote_model=str(getattr(session, "remote_model", "") or ""),
        online_ctx_cap=int(getattr(session, "online_ctx_cap", ONLINE_SOFT_CTX_CAP) or ONLINE_SOFT_CTX_CAP),
        cache_path=cache_path,
    )


def fetch_remote_models(
    *,
    base_url: str = DEFAULT_NANOGPT_URL,
    api_key: str = "",
    require_vpn: str = "mullvad",
    lane: str = "all",
    tools_only: bool = False,
    limit: int = 20,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Fetch live OpenAI/NanoGPT model catalog safely over configured VPN/Tor guard."""
    eff_base = (base_url or DEFAULT_NANOGPT_URL).rstrip("/")
    v1_base = eff_base if eff_base.endswith("/v1") else f"{eff_base}/v1"
    eff_key = api_key or resolve_remote_api_key()
    headers = {"User-Agent": "gintools/2.0", "Accept": "application/json"}
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"

    data: dict[str, Any] | None = None
    for suffix in ("/models?detailed=true", "/models"):
        req = urllib.request.Request(v1_base + suffix, headers=headers, method="GET")
        try:
            with open_remote_request(req, timeout=timeout, require_vpn=require_vpn) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue

    if not isinstance(data, dict):
        return []
    raw_items = filter_tee_routes([it for it in (data.get("data") or data.get("models") or []) if isinstance(it, dict)])
    eff_lane = (lane or "all").strip().lower()
    out: list[dict[str, Any]] = []
    for item in raw_items:
        mid = str(item.get("id") or item.get("model") or "").strip()
        if not mid:
            continue
        low = mid.lower()
        is_tee = low.startswith("tee/")
        is_uncensored = any(tok in low for tok in ("uncensored", "abliterat", "heretic", "dolphin", "lumimaid"))
        supports_tools = bool(item.get("supports_tools") or item.get("tool_calling") or item.get("tools", True))
        if tools_only and not supports_tools:
            continue
        if eff_lane == "tee" and not is_tee:
            continue
        if eff_lane == "uncensored" and not is_uncensored:
            continue
        if eff_lane == "coding" and not any(tok in low for tok in ("deepseek", "qwen", "coder", "glm", "kimi", "claude", "codex")):
            continue
        pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
        p_price = pricing.get("prompt") if pricing.get("prompt") is not None else pricing.get("promptPerMillionTokens")
        c_price = pricing.get("completion") if pricing.get("completion") is not None else pricing.get("completionPerMillionTokens")
        out.append(
            {
                "id": mid,
                "name": str(item.get("name") or mid),
                "context_length": int(item.get("context_length") or item.get("max_context") or 0),
                "max_output_tokens": int(item.get("max_output_tokens") or item.get("max_tokens") or 0),
                "prompt_price": p_price,
                "completion_price": c_price,
                "is_tee": is_tee,
                "is_uncensored": is_uncensored,
                "supports_tools": supports_tools,
                "capabilities": {
                    "vision": bool(item.get("vision") or (isinstance(caps := item.get("capabilities"), list) and "vision" in caps) or (isinstance(caps, dict) and caps.get("vision"))),
                    "reasoning": bool(item.get("reasoning") or (isinstance(caps := item.get("capabilities"), list) and "reasoning" in caps) or (isinstance(caps, dict) and caps.get("reasoning"))),
                },
            }
        )

    def _price_sort_key(entry: dict[str, Any]) -> tuple[int, float, float, str]:
        p_raw, c_raw = entry.get("prompt_price"), entry.get("completion_price")
        try:
            p_val = float(p_raw) if p_raw is not None else None
        except (TypeError, ValueError):
            p_val = None
        try:
            c_val = float(c_raw) if c_raw is not None else None
        except (TypeError, ValueError):
            c_val = None
        if p_val is None and c_val is None:
            return (1, float("inf"), float("inf"), str(entry.get("id") or "").lower())
        eff_p = max(0.0, p_val if p_val is not None else 0.0)
        eff_c = max(0.0, c_val if c_val is not None else 0.0)
        return (0, eff_p + eff_c, eff_p, str(entry.get("id") or "").lower())

    out.sort(key=_price_sort_key)
    out = out[: max(1, int(limit))]
    if out:
        save_cached_remote_models(out)
    return out


def _nanogpt_api_root(base_url: str = "") -> str:
    clean = (base_url or DEFAULT_NANOGPT_URL).rstrip("/")
    return clean[:-3] if clean.endswith("/v1") else clean


def fetch_nanogpt_subscription_usage(
    *,
    api_key: str = "",
    base_url: str = "",
    require_vpn: str = "mullvad",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query NanoGPT `/api/subscription/v1/usage` safely over active VPN/Tor guard."""
    eff_key = api_key or resolve_remote_api_key()
    if not eff_key:
        return {}
    url = (
        f"{_nanogpt_api_root(base_url)}/subscription/v1/usage"
        if base_url
        else NANOGPT_SUBSCRIPTION_USAGE_URL
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {eff_key}",
            "x-api-key": eff_key,
            "Accept": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="GET",
    )
    try:
        with open_remote_request(req, timeout=timeout, require_vpn=require_vpn) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def fetch_nanogpt_balance(
    *,
    api_key: str = "",
    require_vpn: str = "mullvad",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query NanoGPT prepaid USD balance safely over active VPN/Tor guard."""
    eff_key = api_key or resolve_remote_api_key()
    if not eff_key:
        raise RuntimeError("missing NanoGPT API key (set GIN_REMOTE_API_KEY or NANOGPT_API_KEY)")
    req = urllib.request.Request(
        DEFAULT_NANOGPT_BALANCE_URL,
        data=b"{}",
        headers={
            "Authorization": f"Bearer {eff_key}",
            "x-api-key": eff_key,
            "Content-Type": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="POST",
    )
    with open_remote_request(req, timeout=timeout, require_vpn=require_vpn) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    return raw if isinstance(raw, dict) else {"raw": raw}


def _v1_endpoint(base_url: str, path_suffix: str) -> str:
    clean = (base_url or DEFAULT_NANOGPT_URL).rstrip("/")
    v1_base = clean if clean.endswith("/v1") else f"{clean}/v1"
    return f"{v1_base}{path_suffix}"


DEFAULT_REMOTE_VISION_FAST_MODEL = "google/gemini-3.5-flash-lite"
DEFAULT_REMOTE_VISION_FALLBACKS: tuple[str, ...] = (
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "google/gemini-3.5-flash-lite",
    "openai/gpt-4o-mini",
)


def remote_chat_vision(
    *,
    prompt: str,
    image_bytes: bytes,
    mime: str = "image/jpeg",
    base_url: str = "",
    api_key: str = "",
    require_vpn: str = "mullvad",
    model_override: str = "",
    max_tokens: int = 1024,
    max_chars: int = 2200,
    detail: str = "auto",
    timeout: float = 90.0,
) -> tuple[bool, str]:
    """Send one multimodal vision prompt cleanly over active VPN/Tor guard with automatic model fallback."""
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)
    env_vis = get_env_first("GIN_REMOTE_VISION_MODEL", default="").strip()
    if model_override.strip():
        candidates = [model_override.strip(), *[m for m in DEFAULT_REMOTE_VISION_FALLBACKS if m != model_override.strip()]]
    elif env_vis:
        candidates = [env_vis, *[m for m in DEFAULT_REMOTE_VISION_FALLBACKS if m != env_vis]]
    elif (detail or "").strip().lower() == "fast":
        candidates = [DEFAULT_REMOTE_VISION_FAST_MODEL, *[m for m in DEFAULT_REMOTE_VISION_FALLBACKS if m != DEFAULT_REMOTE_VISION_FAST_MODEL]]
    else:
        candidates = [DEFAULT_REMOTE_VISION_MODEL, *[m for m in DEFAULT_REMOTE_VISION_FALLBACKS if m != DEFAULT_REMOTE_VISION_MODEL]]

    if not eff_key:
        return False, "missing remote API key for cloud /see (run `/online key <sk-...>`)"

    clean_prompt, _ = _scrub_remote_text(prompt or "Describe this image clearly.", strip_memories=False)
    b64 = base64.b64encode(image_bytes).decode("ascii")
    eff_max_tok = max(128, min(4096, int(max_tokens or 1024)))
    eff_max_chars = max(400, min(8000, int(max_chars or 2200)))
    img_url_obj: dict[str, Any] = {"url": f"data:{mime};base64,{b64}"}
    if (detail or "").strip().lower() in ("low", "fast"):
        img_url_obj["detail"] = "low"
    elif (detail or "").strip().lower() in ("high", "detailed", "ocr"):
        img_url_obj["detail"] = "high"

    last_err = ""
    for eff_model in candidates:
        payload = {
            "model": eff_model,
            "max_tokens": eff_max_tok,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": clean_prompt},
                        {"type": "image_url", "image_url": img_url_obj},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            _v1_endpoint(eff_base, "/chat/completions"),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {eff_key}",
                "Content-Type": "application/json",
                "User-Agent": "gintools/2.0",
            },
            method="POST",
        )
        try:
            with open_remote_request(req, timeout=timeout, require_vpn=eff_vpn) as resp:
                out_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            last_err = f"remote vision failed ({eff_model}: {_http_error_detail(exc)})"
            if exc.code in (400, 404, 422, 429, 500, 502, 503, 504):
                continue
            return False, last_err
        except Exception as exc:
            last_err = f"remote vision failed ({exc})"
            if "VPN guard" in last_err or "missing remote API key" in last_err:
                return False, last_err
            continue

        choices = out_data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict)).strip()
        txt = str(content or "").strip()
        if txt:
            return True, txt[:eff_max_chars]
        last_err = f"empty remote vision response ({eff_model})"
    return False, last_err or "remote vision failed"


def _http_error_detail(exc: Exception) -> str:
    """Include concise HTTP response body details on HTTPError without hiding transport errors."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
            if body:
                return f"{exc} ({body[:240]})"
        except Exception:
            pass
    return str(exc)


def remote_generate_image(
    *,
    prompt: str,
    out_path: Path,
    width: int = 1024,
    height: int = 1024,
    base_url: str = "",
    api_key: str = "",
    require_vpn: str = "mullvad",
    model_override: str = "",
    timeout: float = 120.0,
) -> tuple[bool, str]:
    """Generate a 2D image via OpenAI/NanoGPT `/v1/images/generations` over active VPN/Tor guard."""
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)
    eff_model = (model_override or get_env_first("GIN_REMOTE_IMAGE_MODEL", default=DEFAULT_REMOTE_IMAGE_MODEL)).strip()
    if not eff_key:
        return False, "missing remote API key for cloud /img (run `/online key <sk-...>`)"

    clean_prompt, _ = _scrub_remote_text(prompt, strip_memories=False)
    payload = {
        "model": eff_model,
        "prompt": clean_prompt,
        "size": f"{max(256, min(2048, int(width)))}x{max(256, min(2048, int(height)))}",
        "response_format": "b64_json",
        "n": 1,
    }
    req = urllib.request.Request(
        _v1_endpoint(eff_base, "/images/generations"),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {eff_key}",
            "Content-Type": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="POST",
    )
    try:
        with open_remote_request(req, timeout=timeout, require_vpn=eff_vpn) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return False, f"remote image generation failed ({_http_error_detail(exc)})"

    items = raw.get("data") or []
    first = items[0] if items and isinstance(items[0], dict) else {}
    img_bytes = b""
    b64_val = str(first.get("b64_json") or "").strip()
    url_val = str(first.get("url") or "").strip()
    if b64_val:
        try:
            img_bytes = base64.b64decode(b64_val)
        except Exception as exc:
            return False, f"invalid base64 image payload: {exc}"
    elif url_val:
        try:
            dl_req = urllib.request.Request(url_val, headers={"User-Agent": "gintools/2.0"})
            with open_remote_request(dl_req, timeout=timeout, require_vpn=eff_vpn) as dl_resp:
                img_bytes = dl_resp.read()
        except Exception as exc:
            return False, f"remote image download failed ({exc})"

    if len(img_bytes) < 64:
        return False, f"remote image response returned empty image ({eff_model})"

    _write_image_bytes(img_bytes, out_path)
    return True, f"via remote:{eff_model}"


def _normalize_image_bytes_for_path(img_bytes: bytes, out_path: Path) -> bytes:
    """Re-encode downloaded JPEG/WebP payloads as PNG when saving to a `.png` file."""
    if not img_bytes or out_path.suffix.lower() != ".png" or img_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return img_bytes
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(img_bytes)) as im:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return img_bytes


def _write_image_bytes(img_bytes: bytes, out_path: Path) -> None:
    norm = _normalize_image_bytes_for_path(img_bytes, out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    tmp.write_bytes(norm)
    tmp.replace(out_path)


DEFAULT_REMOTE_EDIT_MODEL = "blackforestlabs/flux-3/klein/edit-image"
DEFAULT_REMOTE_CHARACTER_EDIT_MODEL = "qwen-image-2.1/edit"
DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL = "qwen-edit-uncensored"
DEFAULT_REMOTE_LAYERIZE_MODEL = "bytedance/seedream/v5/flash/layerize"
DEFAULT_REMOTE_RMBG_MODEL = "bria/rmbg-3"


def _is_policy_or_region_block(err_msg: str) -> bool:
    low = str(err_msg or "").lower()
    return any(tok in low for tok in ("country_restrict", "content_policy_violation", "safety filter"))


def _encode_image_data_url(image_path: Path) -> str:
    import mimetypes

    mime, _ = mimetypes.guess_type(str(image_path))
    eff_mime = mime if mime and mime.startswith("image/") else "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{eff_mime};base64,{b64}"


def _download_or_decode_image_item(
    item: dict[str, Any],
    *,
    require_vpn: str,
    timeout: float,
) -> tuple[bytes, str]:
    b64_val = str(item.get("b64_json") or "").strip()
    url_val = str(item.get("url") or "").strip()
    if b64_val:
        try:
            return base64.b64decode(b64_val), ""
        except Exception as exc:
            return b"", f"invalid base64 image payload: {exc}"
    if url_val:
        try:
            dl_req = urllib.request.Request(url_val, headers={"User-Agent": "gintools/2.0"})
            with open_remote_request(dl_req, timeout=timeout, require_vpn=require_vpn) as dl_resp:
                return dl_resp.read(), ""
        except Exception as exc:
            return b"", f"remote image download failed ({exc})"
    return b"", "remote image response item missing b64_json/url"


def remote_edit_image(
    *,
    prompt: str,
    image_path: Path,
    out_path: Path,
    extra_image_paths: list[Path] | None = None,
    base_url: str = "",
    api_key: str = "",
    require_vpn: str = "mullvad",
    model_override: str = "",
    default_model: str = "",
    resolution: str = "1k",
    aspect_ratio: str = "1:1",
    n: int = 1,
    out_dir: Path | None = None,
    fallback_models: tuple[str, ...] = (),
    timeout: float = 150.0,
) -> tuple[bool, str]:
    """Edit or layerize a local image via NanoGPT `/api/v1/images` over active VPN/Tor guard."""
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)
    eff_model = (
        model_override
        or default_model
        or get_env_first("GIN_REMOTE_EDIT_MODEL", default=DEFAULT_REMOTE_CHARACTER_EDIT_MODEL)
    ).strip()
    if not eff_key:
        return False, "missing remote API key for image editing (run `/online key <sk-...>`)"
    if not Path(image_path).is_file():
        return False, f"source image not found: {image_path}"

    refs = [
        {"type": "image_url", "image_url": {"url": _encode_image_data_url(Path(image_path))}},
    ]
    for ex_p in extra_image_paths or []:
        if Path(ex_p).is_file():
            refs.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(Path(ex_p))}})

    clean_prompt, _ = _scrub_remote_text(prompt, strip_memories=False)
    models_to_try = [eff_model]
    if fallback_models and not model_override:
        for fb in fallback_models:
            if fb and fb not in models_to_try:
                models_to_try.append(fb)

    raw: dict[str, Any] = {}
    used_model = eff_model
    last_err = ""
    for cand_model in models_to_try:
        low_model = cand_model.lower()
        is_layerize = "layerize" in low_model
        is_single_mask = any(k in low_model for k in ("rmbg", "remove-background", "birefnet", "sam-3", "sam3"))
        is_klein = "flux-3" in low_model or "klein" in low_model

        cand_refs = refs[:1] if (is_layerize or is_single_mask) else refs
        eff_n = 1 if (is_layerize or is_single_mask) else max(1, min(8, int(n)))

        payload: dict[str, Any] = {
            "model": cand_model,
            "prompt": clean_prompt,
            "input_references": cand_refs,
            "n": eff_n,
        }
        res_raw = str(resolution or "").strip()
        res_low = res_raw.lower()
        if is_layerize:
            layer_res_map = {"": "auto", "auto": "auto", "1k": "auto_1K", "1.5k": "auto_1.5K", "2k": "auto_2K"}
            payload["resolution"] = layer_res_map.get(res_low, res_raw or "auto")
        elif is_single_mask:
            payload["resolution"] = "auto"
        elif is_klein:
            klein_res_map = {"1k": "1024x1024", "1.5k": "1536x1536", "2k": "2048x2048", "auto": "1024x1024"}
            payload["resolution"] = klein_res_map.get(res_low, res_raw or "1024x1024")
        elif res_raw:
            payload["resolution"] = res_raw

        if aspect_ratio and not (is_layerize or is_single_mask or is_klein):
            payload["aspect_ratio"] = str(aspect_ratio).strip()

        req = urllib.request.Request(
            _v1_endpoint(eff_base, "/images"),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {eff_key}",
                "Content-Type": "application/json",
                "User-Agent": "gintools/2.0",
            },
            method="POST",
        )
        try:
            with open_remote_request(req, timeout=timeout, require_vpn=eff_vpn) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            used_model = cand_model
            last_err = ""
            break
        except Exception as exc:
            detail = _http_error_detail(exc)
            last_err = f"remote image edit failed ({cand_model}: {detail})"
            low_det = detail.lower()
            is_auth_or_quota = any(
                tok in low_det
                for tok in ("unauthorized", "invalid api key", "http error 401", "http error 402", "insufficient", "quota")
            )
            if (not is_auth_or_quota or _is_policy_or_region_block(detail)) and cand_model != models_to_try[-1]:
                continue
            return False, last_err

    if last_err:
        return False, last_err

    eff_model = used_model
    items = [it for it in (raw.get("data") or raw.get("images") or []) if isinstance(it, dict)]
    if not items:
        return False, f"remote image edit returned empty data ({eff_model})"

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for idx, it in enumerate(items):
            img_bytes, dl_err = _download_or_decode_image_item(it, require_vpn=eff_vpn, timeout=timeout)
            if len(img_bytes) < 64:
                continue
            target = out_dir / f"layer_{idx:02d}.png"
            _write_image_bytes(img_bytes, target)
            saved.append(target)
        if not saved:
            return False, f"remote layerize returned no valid images ({eff_model})"
        return True, f"via remote:{eff_model} ({len(saved)} layers -> {out_dir})"

    img_bytes, dl_err = _download_or_decode_image_item(items[0], require_vpn=eff_vpn, timeout=timeout)
    if len(img_bytes) < 64:
        return False, dl_err or f"remote image edit returned empty image ({eff_model})"
    _write_image_bytes(img_bytes, out_path)
    return True, f"via remote:{eff_model}"

def filter_tee_routes(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prune NanoGPT catalog of models that are unavailable or paused for TEE verification."""
    return [
        m for m in catalog
        if m.get("available", True) and m.get("status") != "paused"
    ]


def send_remote_data_request(
    endpoint: str,  # "web/search" (-> /api/web) or "url/scrape" (-> /api/scrape-urls)
    payload: dict[str, Any],
    api_key: str = "",
    base_url: str = "",
    require_vpn: str = "mullvad",
    timeout: float = 60.0,
) -> tuple[bool, Any]:
    """Unified NanoGPT Web Search (`/api/web`) and URL Scrape (`/api/scrape-urls`) wrapper."""
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    if not eff_key:
        return False, "missing remote API key"
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)
    api_root = _nanogpt_api_root(eff_base)
    ep = str(endpoint or "").strip().lstrip("/")
    eff_payload = dict(payload or {})
    if isinstance(eff_payload.get("query"), str):
        eff_payload["query"], _ = _scrub_remote_text(eff_payload["query"], strip_memories=False)
    if ep in ("web/search", "web"):
        url = f"{api_root}/web"
    elif ep in ("url/scrape", "scrape-urls", "scrape"):
        url = f"{api_root}/scrape-urls"
    else:
        url = _v1_endpoint(eff_base, f"/data/{ep}")
    data = json.dumps(eff_payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {eff_key}",
            "x-api-key": eff_key,
            "Content-Type": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="POST",
    )
    try:
        with open_remote_request(req, timeout=float(timeout), require_vpn=eff_vpn) as resp:
            if resp.status == 200:
                return True, json.loads(resp.read().decode("utf-8", errors="replace"))
            return False, f"API Error {resp.status}: {resp.read().decode('utf-8', errors='replace')}"
    except Exception as exc:
        return False, _http_error_detail(exc)


def send_remote_rerank(
    query: str,
    documents: list[str],
    api_key: str = "",
    base_url: str = "",
    require_vpn: str = "mullvad",
    timeout: float = 30.0,
) -> tuple[bool, list[int]]:
    """Rerank documents based on query using NanoGPT's `/api/v1/rerank`."""
    if not query.strip() or not documents:
        return False, []
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    if not eff_key:
        return False, []
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)

    clean_q, _ = _scrub_remote_text(query, strip_memories=False)
    clean_docs = [_scrub_remote_text(str(d), strip_memories=False)[0] for d in documents]
    url = _v1_endpoint(eff_base, "/rerank")
    payload = {"query": clean_q, "documents": clean_docs}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {eff_key}",
            "x-api-key": eff_key,
            "Content-Type": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="POST",
    )
    try:
        with open_remote_request(req, timeout=float(timeout), require_vpn=eff_vpn) as resp:
            if resp.status != 200:
                return False, []
            res = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(res, dict):
            return False, []
        raw_items = res.get("results") if isinstance(res.get("results"), list) else res.get("rankings")
        if not isinstance(raw_items, list):
            return False, []
        ordered: list[int] = []
        seen: set[int] = set()
        for item in raw_items:
            idx = item.get("index") if isinstance(item, dict) else item
            if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen:
                seen.add(idx)
                ordered.append(idx)
        return (bool(ordered), ordered)
    except Exception:
        return False, []


def send_remote_tts(
    text: str,
    model: str = "google/gemini-3.8-flash-tts",
    api_key: str = "",
    base_url: str = "",
    require_vpn: str = "mullvad",
    timeout: float = 45.0,
) -> tuple[bool, bytes]:
    """Cloud TTS fallback via NanoGPT `/api/v1/audio/speech`."""
    if not text.strip():
        return False, b""
    eff_vpn = normalize_require_vpn(require_vpn)
    eff_key = api_key or resolve_remote_api_key()
    if not eff_key:
        return False, b""
    eff_base = base_url or resolve_remote_base_url(require_vpn=eff_vpn)

    clean_text, _ = _scrub_remote_text(text, strip_memories=False)
    url = _v1_endpoint(eff_base, "/audio/speech")
    payload = {"input": clean_text, "model": model}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {eff_key}",
            "x-api-key": eff_key,
            "Content-Type": "application/json",
            "User-Agent": "gintools/2.0",
        },
        method="POST",
    )
    try:
        with open_remote_request(req, timeout=float(timeout), require_vpn=eff_vpn) as resp:
            if resp.status == 200:
                audio = resp.read()
                return (len(audio) > 64, audio if len(audio) > 64 else b"")
            return False, b""
    except Exception:
        return False, b""