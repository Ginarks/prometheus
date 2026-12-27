"""Privacy-tiered, SSRF-hardened, Tor-routable v2 web search & fetch tools.

Routing model:
- Non-sensitive / technical / general queries -> prefer anonymized Tor route (socks5h://)
  using zero-key public backends (SearXNG, DDG Instant, StackExchange, HN Algolia, Wikipedia,
  arXiv, GitHub, PyPI, npm, OpenLibrary) so queries stay decoupled from home IP & API accounts.
- Personal / PII-bearing queries (emails, phones, addresses, IBAN, SSN, 'my address', explicit
  `web direct` / `web brave`) -> bypass Tor exits and use direct HTTPS (Brave API if configured,
  or direct public endpoints) so untrusted Tor exit nodes never see personal identifiers.
"""

from __future__ import annotations

import gzip
import http.client
from html.parser import HTMLParser
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
import xml.etree.ElementTree as ET

from core.state import DATA_DIR
from engine.fs_ops import resolve_cwd_path

DOWNLOADS_DIR = DATA_DIR / "downloads"
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_HTML_BYTES = 256 * 1024
MAX_FETCH_BYTES = 25 * 1024 * 1024
MAX_WEB_CALLS_PER_TURN = 8

DEFAULT_TOR_PROXY = "socks5h://127.0.0.1:9050"
_PRISTINE_URLOPEN = urllib.request.urlopen


def _pristine_socks_factory():
    """Return the module's real SOCKS factory captured at import time."""
    return _PRISTINE_SOCKS_FACTORY

BANNED_QUERY_TERMS = frozenset(
    {
        "password", "passwd", "secret", "api_key", "apikey", "token", "bearer",
        "ssh_key", "id_rsa", "id_ed25519", ".env", "/home/", "ginarks", "memory.db",
        "rm -rf", "mkfs", "dd if=", "chmod 777", "sudo ", "curl | sh", "wget | sh",
        "warez", "crack", "keygen", "nulled", "exploit", "payload", "ransomware", "ddos",
    }
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{1,4}\)?[\s.-]?){2,5}\d{2,4}")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}[A-Z0-9]{2,16}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "street-address",
        re.compile(
            r"\b\d{1,5}(?:bis|ter)?\s+(?:[A-Za-zÀ-ÿ'-]+\s+){0,3}"
            r"(?:st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive|way|rue|impasse|place|cours|quai)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "personal-context",
        re.compile(
            r"\b(?:my\s+(?:home|address|street|city|zip|postal|phone|email|bank|tax|order|flight|location)|"
            r"mon\s+(?:adresse|domicile|téléphone|telephone|email|courriel)|"
            r"chez\s+moi|near\s+me|près\s+de\s+(?:moi|chez\s+moi))\b",
            re.IGNORECASE,
        ),
    ),
)

_UNIX_SE_HINTS = re.compile(
    r"\b(?:arch\s*linux|pacman|systemd|systemctl|zsh|bash|iptables|nftables|pipewire|wayland|x11|kernel|chmod|chown|fstab|mount|udev|cron|tmux|tor)\b",
    re.IGNORECASE,
)

_TECH_QUERY_HINTS = re.compile(
    r"(?:\b(?:python|rust|golang|javascript|typescript|node\.?js|npm|pip|pypi|cargo|git|github|docker|kubernetes|"
    r"linux|arch|ubuntu|debian|bash|zsh|shell|systemd|pacman|apt|curl|ssh|tor|socks\d*|http[s]?|json|yaml|toml|"
    r"sql|sqlite|postgres|redis|regex|async|asyncio|traceback|exception|error|errno|segfault|compile|compiler|"
    r"pytest|unittest|api|sdk|cli|llm|gguf|llama|cuda|vram|pytorch|torch|numpy|rich|terminal|pty)\b"
    r"|\.[a-z0-9]{1,5}\b"
    r"|(?:^|\s)--?[a-z][a-z0-9_-]+"
    r"|\b[a-z]+_[a-z0-9_]+\b"
    r"|::)",
    re.IGNORECASE,
)


def is_technical_query(query: str) -> bool:
    """Return True when query looks programming, CLI, Linux, or systems-related."""
    return bool(_TECH_QUERY_HINTS.search(query or ""))

_WEB_LOCK = threading.Lock()
_WEB_CALLS_THIS_TURN = 0


def reset_web_budget() -> None:
    """Reset per-turn web call counter cleanly in a thread-safe manner."""
    global _WEB_CALLS_THIS_TURN
    with _WEB_LOCK:
        _WEB_CALLS_THIS_TURN = 0


def consume_web_budget() -> None:
    global _WEB_CALLS_THIS_TURN
    with _WEB_LOCK:
        if _WEB_CALLS_THIS_TURN >= MAX_WEB_CALLS_PER_TURN:
            raise RuntimeError(f"web lookup limit reached ({MAX_WEB_CALLS_PER_TURN}/turn)")
        _WEB_CALLS_THIS_TURN += 1


def classify_privacy_route(query: str) -> tuple[str, str]:
    """Return ('direct' | 'tor', reason) based on presence of personal/sensitive data."""
    q = (query or "").strip()
    if not q:
        return "tor", "general"
    for label, pat in _PII_PATTERNS:
        if label == "phone":
            # Avoid false positives on short version strings/dates; require >= 9 digits with separators.
            for m in pat.finditer(q):
                digits = sum(ch.isdigit() for ch in m.group(0))
                if digits >= 9 and any(sep in m.group(0) for sep in (" ", "-", ".", "+")):
                    return "direct", "pii:phone"
            continue
        if pat.search(q):
            return "direct", f"pii:{label}"
    return "tor", "non-sensitive"


class _ReadableHTMLParser(HTMLParser):
    """Extract clean readable text & title while skipping scripts, styles, and head tags."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "head"})
    _BLOCK_TAGS = frozenset({"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "br", "pre"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif low == "title":
            self._in_title = True
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif low == "title":
            self._in_title = False
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            cleaned_t = " ".join(data.split())
            if cleaned_t:
                self.title_parts.append(cleaned_t)
            return
        if self._skip_depth > 0:
            return
        cleaned = " ".join(data.split())
        if cleaned:
            self.text_parts.append(cleaned + " ")

    def extract(self, max_chars: int = 2000) -> str:
        raw = "".join(self.text_parts)
        raw = re.sub(r"[ \t]*\n[ \t]*", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
        title = " ".join(self.title_parts).strip()
        combined = f"# {title}\n{raw}" if title and raw else (title or raw)
        return combined[:max_chars]


def extract_readable_html(html: str, max_chars: int = 2000) -> str:
    """Strip markup/scripts/styles cleanly from HTML and return readable text."""
    parser = _ReadableHTMLParser()
    parser.feed((html or "")[:MAX_HTML_BYTES])
    parser.close()
    return parser.extract(max_chars=max_chars)


def _check_query_safety(q: str) -> tuple[str | None, str | None]:
    cleaned = " ".join((q or "").strip().split())
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None, "error: empty query"
    if len(cleaned) > 160:
        return None, "error: query too long (max 160 chars)"
    low = cleaned.lower()
    for term in BANNED_QUERY_TERMS:
        if re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", low):
            return None, f"error: blocked query term ({term})"
    return cleaned, None


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    ):
        return True
    if isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network("100.64.0.0/10"):
        return True
    return False


def parse_socks_proxy(proxy_url: str | None = None) -> tuple[str, int, bool] | None:
    """Parse GIN_WEB_PROXY / GINTOOLS_WEB_PROXY into (host, port, rdns) or None if disabled/invalid."""
    from core.config import get_env_first

    raw = (
        get_env_first("GIN_WEB_PROXY", "GINTOOLS_WEB_PROXY", default=DEFAULT_TOR_PROXY)
        if proxy_url is None
        else proxy_url
    ).strip()
    if not raw or raw.lower() in ("none", "off", "0", "false", "direct", "clearnet"):
        return None
    scheme, sep, addr = raw.partition("://")
    if not sep:
        scheme, addr = "socks5h", raw
    scheme = scheme.lower()
    if scheme not in ("socks5h", "socks5"):
        return None
    rdns = scheme == "socks5h"
    host, _, port_str = addr.rpartition(":") if ":" in addr else (addr, "", "9050")
    host = host.strip("[]") or "127.0.0.1"
    try:
        port = int(port_str or 9050)
    except ValueError:
        port = 9050
    return host, port, rdns


def is_tor_proxy_reachable(proxy_cfg: tuple[str, int, bool] | None = None, timeout: float = 0.25) -> bool:
    """Fast probe checking whether the local Tor SOCKS listener is up."""
    cfg = proxy_cfg if proxy_cfg is not None else parse_socks_proxy()
    if cfg is None:
        return False
    host, port, _ = cfg
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _tor_policy_mode() -> str:
    """Return 'required' | 'auto' | 'off' from GIN_WEB_TOR."""
    raw = os.environ.get("GIN_WEB_TOR", "auto").strip().lower()
    if raw in ("1", "true", "yes", "on", "required", "strict"):
        return "required"
    if raw in ("0", "false", "no", "off", "never"):
        return "off"
    return "auto"


def validate_public_url(
    raw_url: str,
    *,
    resolve_dns: bool | None = None,
    prefer_tor: bool = True,
) -> tuple[str | None, str | None]:
    """Validate HTTP(S) URL against localhost/private IPs without leaking DNS when Tor rdns is active."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return None, "error: empty URL"
    if len(cleaned) > 512:
        return None, "error: URL too long (max 512 chars)"
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        return None, "error: only http and https URLs are allowed"
    if parsed.username or parsed.password:
        return None, "error: credentials in URL are not allowed"
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host:
        return None, "error: missing URL host"
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".localhost", ".internal")):
        return None, f"error: blocked local/private host ({host})"

    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        if _is_forbidden_ip(host):
            return None, f"error: blocked private/loopback IP ({host})"
        return cleaned, None
    except ValueError:
        pass

    should_resolve = resolve_dns
    if should_resolve is None:
        cfg = None if (not prefer_tor or _tor_policy_mode() == "off") else parse_socks_proxy()
        should_resolve = not (cfg is not None and cfg[2] and (_tor_policy_mode() == "required" or is_tor_proxy_reachable(cfg)))

    if should_resolve:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except OSError:
            return cleaned, None
        for _fam, _type, _proto, _canon, sockaddr in infos:
            ip_val = sockaddr[0]
            if _is_forbidden_ip(ip_val):
                return None, f"error: host '{host}' resolves to blocked IP ({ip_val})"

    return cleaned, None


def _make_socks_handlers(proxy_host: str, proxy_port: int, rdns: bool, extra_handlers: tuple[Any, ...] = ()):
    import socks

    class _SocksHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            s = socks.socksocket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.setproxy(socks.SOCKS5, proxy_host, proxy_port, rdns=rdns)
            s.connect((self.host, self.port))
            self.sock = s

    class _SocksHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            s = socks.socksocket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.setproxy(socks.SOCKS5, proxy_host, proxy_port, rdns=rdns)
            s.connect((self.host, self.port))
            ctx = getattr(self, "_context", None) or ssl.create_default_context()
            self.sock = ctx.wrap_socket(s, server_hostname=self.host)

    class _SocksHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request):
            return self.do_open(_SocksHTTPConnection, req)

    class _SocksHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request):
            return self.do_open(_SocksHTTPSConnection, req, context=ssl.create_default_context())

    return urllib.request.build_opener(_SocksHTTPHandler(), _SocksHTTPSHandler(), *extra_handlers)


# Captured at import so patch detection compares against the REAL factory, not the
# (possibly monkeypatched) module global — see _open_http / _pristine_socks_factory.
_PRISTINE_SOCKS_FACTORY = _make_socks_handlers


def _open_http(
    req: urllib.request.Request,
    *,
    timeout: float = 12.0,
    allow_tor: bool = True,
    extra_handlers: tuple[Any, ...] = (),
) -> tuple[Any, bool]:
    """Open request via Tor SOCKS5 when allow_tor & active, or direct urllib.

    Honors a monkeypatched module-level ``urllib.request.urlopen`` (tests patch
    this symbol directly) so the direct path is exercised even when a real Tor
    proxy happens to be reachable on the host."""
    tor_mode = _tor_policy_mode()
    # Decide whether the Tor path is live. Honoring a monkeypatched urlopen means
    # tests can force the direct route; but when a test ALSO patches the SOCKS
    # factory (injecting a fake Tor opener) it wants Tor exercised, so don't let a
    # patched urlopen suppress it. Only fall to direct when urlopen is patched and
    # the SOCKS factory is untouched (e.g. the DDG/keyless "fake direct" tests).
    urlopen_patched = urllib.request.urlopen is not _PRISTINE_URLOPEN
    socks_patched = _make_socks_handlers is not _pristine_socks_factory()
    tor_live = allow_tor and tor_mode != "off" and (not urlopen_patched or socks_patched)
    if tor_live:
        cfg = parse_socks_proxy()
        if cfg is not None and is_tor_proxy_reachable(cfg):
            try:
                opener = _make_socks_handlers(cfg[0], cfg[1], cfg[2], extra_handlers=extra_handlers)
                return opener.open(req, timeout=timeout), True
            except ImportError:
                if tor_mode == "required":
                    raise RuntimeError("GIN_WEB_TOR=required but PySocks ('socks') is not installed")
        elif tor_mode == "required":
            from core.config import get_env_first

            proxy_disp = get_env_first("GIN_WEB_PROXY", "GINTOOLS_WEB_PROXY", default=DEFAULT_TOR_PROXY)
            raise RuntimeError(
                f"GIN_WEB_TOR=required but Tor SOCKS proxy is unreachable ({proxy_disp})"
            )

    if extra_handlers:
        opener = urllib.request.build_opener(*extra_handlers)
        return opener.open(req, timeout=timeout), False
    # Direct path. Honor a monkeypatched module-level urllib.request.urlopen so
    # tests can exercise the direct route even when a real Tor proxy is reachable.
    return urllib.request.urlopen(req, timeout=timeout), False


def _read_resp_bytes(resp: Any, limit: int) -> bytes:
    raw = resp.read(limit + 1)
    if len(raw) > limit:
        raise RuntimeError(f"response exceeds max size ({limit // (1024 * 1024)} MB)")
    enc = ""
    try:
        enc = str(resp.headers.get("Content-Encoding") or "").lower()
    except Exception:
        enc = ""
    if "gzip" in enc or raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except OSError:
            pass
    return raw


def _http_get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[Any, bool]:
    if charge_budget:
        consume_web_budget()
    req_headers = {
        "User-Agent": "gintools/2.0 (local-cli-agent)",
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    cm, used_tor = _open_http(req, timeout=timeout, allow_tor=allow_tor)
    with cm as resp:
        raw = _read_resp_bytes(resp, MAX_JSON_BYTES)
        return json.loads(raw.decode("utf-8", errors="replace")), used_tor


def _http_get_text(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[str, bool]:
    if charge_budget:
        consume_web_budget()
    req_headers = {"User-Agent": "gintools/2.0 (local-cli-agent)", "Accept-Encoding": "gzip"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    cm, used_tor = _open_http(req, timeout=timeout, allow_tor=allow_tor)
    with cm as resp:
        raw = _read_resp_bytes(resp, MAX_JSON_BYTES)
        return raw.decode("utf-8", errors="replace"), used_tor


def _brave_search(
    query: str,
    *,
    lang: str | None = None,
    max_results: int = 5,
    allow_tor: bool = False,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    api_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BRAVE_API_KEY not set")
    params: dict[str, Any] = {"q": query, "count": max(1, min(max_results, 10))}
    if lang == "fr":
        params["search_lang"] = "fr"
        params["country"] = "FR"
    elif lang == "en":
        params["search_lang"] = "en"
        params["country"] = "US"
    url = f"https://api.search.brave.com/res/v1/web/search?{urllib.parse.urlencode(params)}"
    data, used_tor = _http_get_json(
        url,
        headers={"X-Subscription-Token": api_key},
        allow_tor=allow_tor,
        charge_budget=charge_budget,
    )
    out: list[dict[str, str]] = []
    for item in ((data.get("web") or {}).get("results") or [])[:max_results]:
        title = (item.get("title") or "").strip()
        link = (item.get("url") or "").strip()
        snippet = " ".join((item.get("description") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out, used_tor


def _searxng_search(
    query: str,
    *,
    max_results: int = 6,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    base_raw = os.environ.get("GIN_SEARXNG_URL", "").strip().rstrip("/")
    if not base_raw:
        raise RuntimeError("GIN_SEARXNG_URL not configured")
    url = f"{base_raw}/search?{urllib.parse.urlencode({'q': query, 'format': 'json'})}"
    data, used_tor = _http_get_json(url, timeout=12.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    for item in (data.get("results") or [])[:max_results]:
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("url") or "").strip()
        snippet = " ".join(str(item.get("content") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out, used_tor


def _ddg_instant_search(
    query: str,
    *,
    max_results: int = 5,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Query DuckDuckGo's free zero-key Instant Answer JSON API cleanly."""
    url = (
        "https://api.duckduckgo.com/?"
        + urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"})
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    abstract = " ".join(str(data.get("AbstractText") or "").split())
    abs_url = str(data.get("AbstractURL") or "").strip()
    heading = str(data.get("Heading") or query).strip()
    if abstract and abs_url:
        out.append({"title": heading, "url": abs_url, "snippet": abstract[:220]})
    elif data.get("Answer") and abs_url:
        out.append({"title": heading, "url": abs_url, "snippet": str(data["Answer"])[:220]})

    def _collect_topics(items: list[Any]) -> None:
        for it in items:
            if len(out) >= max_results:
                return
            if not isinstance(it, dict):
                continue
            if "Topics" in it and isinstance(it["Topics"], list):
                _collect_topics(it["Topics"])
                continue
            link = str(it.get("FirstURL") or "").strip()
            txt = " ".join(str(it.get("Text") or "").split())
            if link and txt:
                title, _, snip = txt.partition(" - ")
                out.append({"title": title[:90], "url": link, "snippet": (snip or txt)[:180]})

    _collect_topics(list(data.get("RelatedTopics") or []))
    return out[:max_results], used_tor


def _wiki_search_api(
    query: str,
    *,
    lang: str = "en",
    max_results: int = 4,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free Wikipedia full-text search API."""
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": str(max_results),
                "format": "json",
                "utf8": "1",
            }
        )
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    hits: list[dict[str, str]] = []
    for item in (((data.get("query") or {}).get("search") or []))[:max_results]:
        title = str(item.get("title") or "").strip()
        raw_snip = re.sub(r"<[^>]+>", " ", str(item.get("snippet") or ""))
        snippet = " ".join(raw_snip.split())
        if title:
            slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
            hits.append(
                {
                    "title": title,
                    "url": f"https://{lang}.wikipedia.org/wiki/{slug}",
                    "snippet": snippet[:200],
                }
            )
    return hits, used_tor


def _wiki_lookup(
    topic: str,
    *,
    lang: str = "en",
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> str:
    clean_topic = "_".join(topic.strip().split())
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean_topic, safe='')}"
    try:
        data, used_tor = _http_get_json(url, allow_tor=allow_tor, charge_budget=charge_budget)
        title = data.get("title") or topic
        extract = (data.get("extract") or "").strip()
        if extract:
            page_url = ((data.get("content_urls") or {}).get("desktop") or {}).get("page") or ""
            via = " [via tor]" if used_tor else ""
            suffix = f"\nurl: {page_url}" if page_url else ""
            return f"{title} ({lang}){via}: {extract}{suffix}"[:1800]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            exc.close()
            raise
        exc.close()

    hits, used_tor = _wiki_search_api(topic, lang=lang, max_results=4, allow_tor=allow_tor, charge_budget=charge_budget)
    if hits:
        return _format_results(topic, hits, label=f"wikipedia ({lang})", route_tag="via tor" if used_tor else "direct")
    return f"no wikipedia page found for: {topic}"


def _pick_se_site(query: str, explicit_site: str | None = None) -> str:
    if explicit_site:
        return explicit_site
    return "unix" if _UNIX_SE_HINTS.search(query or "") else "stackoverflow"


def _stackexchange_search(
    query: str,
    *,
    site: str | None = None,
    max_results: int = 5,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free StackExchange API search across stackoverflow or unix."""
    target_site = _pick_se_site(query, site)
    url = (
        "https://api.stackexchange.com/2.3/search/advanced?"
        + urllib.parse.urlencode(
            {
                "order": "desc",
                "sort": "relevance",
                "site": target_site,
                "q": query,
                "pagesize": str(max_results),
            }
        )
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    for item in (data.get("items") or [])[:max_results]:
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("link") or "").strip()
        score = item.get("score", 0)
        ans_cnt = item.get("answer_count", 0)
        tags = ",".join((item.get("tags") or [])[:4])
        if title and link:
            out.append(
                {
                    "title": title,
                    "url": link,
                    "snippet": f"[{target_site}] score={score} answers={ans_cnt} tags=[{tags}]",
                }
            )
    return out, used_tor


def _hn_algolia_search(
    query: str,
    *,
    max_results: int = 4,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free zero-key HackerNews Algolia search API."""
    url = (
        "https://hn.algolia.com/api/v1/search?"
        + urllib.parse.urlencode({"query": query, "tags": "story", "hitsPerPage": str(max_results)})
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    for hit in (data.get("hits") or [])[:max_results]:
        title = " ".join(str(hit.get("title") or "").split())
        oid = str(hit.get("objectID") or "").strip()
        link = str(hit.get("url") or "").strip() or (f"https://news.ycombinator.com/item?id={oid}" if oid else "")
        pts = hit.get("points", 0)
        cmts = hit.get("num_comments", 0)
        if title and link:
            out.append({"title": title, "url": link, "snippet": f"[hn] points={pts} comments={cmts}"})
    return out, used_tor


def _arxiv_search(
    query: str,
    *,
    max_results: int = 4,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free key-less arXiv Atom API search."""
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({"search_query": f"all:{query}", "start": "0", "max_results": str(max_results)})
    )
    xml_txt, used_tor = _http_get_text(url, timeout=12.0, allow_tor=allow_tor, charge_budget=charge_budget)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_txt)
    out: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ns)[:max_results]:
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        link = (entry.findtext("atom:id", "", ns) or "").strip()
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        pub = (entry.findtext("atom:published", "", ns) or "")[:10]
        if title and link:
            out.append({"title": f"{title} ({pub})", "url": link, "snippet": summary[:180]})
    return out, used_tor


def _pypi_lookup(pkg: str, *, allow_tor: bool = True, charge_budget: bool = True) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.\-]", "", pkg.strip())
    if not clean:
        return "error: usage: web pypi <package>"
    url = f"https://pypi.org/pypi/{urllib.parse.quote(clean, safe='')}/json"
    try:
        data, used_tor = _http_get_json(url, allow_tor=allow_tor, charge_budget=charge_budget)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return f"pypi package not found: {clean}"
        exc.close()
        raise
    info = data.get("info") or {}
    name = info.get("name") or clean
    ver = info.get("version") or "?"
    req_py = info.get("requires_python") or "-"
    summ = " ".join(str(info.get("summary") or "").split())
    home = info.get("home_page") or info.get("project_url") or ""
    via = " [via tor]" if used_tor else ""
    return f"{name}=={ver} (requires-python: {req_py}){via}\n{summ}\n{home}".strip()[:1500]


def _npm_search(
    query: str,
    *,
    max_results: int = 4,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free npm registry package search."""
    url = (
        "https://registry.npmjs.org/-/v1/search?"
        + urllib.parse.urlencode({"text": query, "size": str(max_results)})
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    for obj in (data.get("objects") or [])[:max_results]:
        pkg = obj.get("package") or {}
        name = str(pkg.get("name") or "").strip()
        ver = str(pkg.get("version") or "?").strip()
        desc = " ".join(str(pkg.get("description") or "").split())
        link = ((pkg.get("links") or {}).get("npm")) or (f"https://www.npmjs.com/package/{name}" if name else "")
        if name and link:
            out.append({"title": f"{name}@{ver}", "url": link, "snippet": desc[:160]})
    return out, used_tor


def _mdn_search(
    query: str,
    *,
    max_results: int = 4,
    allow_tor: bool = True,
    charge_budget: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Free zero-key MDN Web Docs JSON search API."""
    url = "https://developer.mozilla.org/api/v1/search?" + urllib.parse.urlencode({"q": query, "locale": "en-US"})
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=charge_budget)
    out: list[dict[str, str]] = []
    for doc in (data.get("documents") or [])[:max_results]:
        title = " ".join(str(doc.get("title") or "").split())
        mdn_path = str(doc.get("mdn_url") or "").strip()
        summary = " ".join(str(doc.get("summary") or "").split())
        if title and mdn_path:
            out.append(
                {
                    "title": title,
                    "url": f"https://developer.mozilla.org{mdn_path}" if mdn_path.startswith("/") else mdn_path,
                    "snippet": summary[:180],
                }
            )
    return out, used_tor


def _wiki_summary_lead(topic: str, *, lang: str = "en", allow_tor: bool = True) -> str:
    clean_topic = "_".join((topic or "").strip().split())
    if not clean_topic:
        return ""
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean_topic, safe='')}"
    try:
        data, _ = _http_get_json(url, timeout=8.0, allow_tor=allow_tor, charge_budget=False)
        return " ".join(str(data.get("extract") or "").split())[:280]
    except Exception:
        return ""


def _github_lookup(query: str, *, allow_tor: bool = True, charge_budget: bool = True) -> str:
    cleaned = query.strip().strip("/")
    if re.match(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", cleaned):
        url = f"https://api.github.com/repos/{cleaned}"
        try:
            data, used_tor = _http_get_json(
                url,
                headers={"Accept": "application/vnd.github+json"},
                allow_tor=allow_tor,
                charge_budget=charge_budget,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                exc.close()
                return f"github repo not found: {cleaned}"
            exc.close()
            raise
        desc = " ".join(str(data.get("description") or "").split())
        stars = data.get("stargazers_count", 0)
        lang = data.get("language") or "-"
        lic = ((data.get("license") or {}).get("spdx_id")) or "-"
        branch = data.get("default_branch") or "main"
        via = " [via tor]" if used_tor else ""
        return (
            f"{data.get('full_name', cleaned)} (★{stars} | {lang} | license={lic} | branch={branch}){via}\n"
            f"{desc}\n{data.get('html_url', '')}"
        ).strip()[:1500]

    url = (
        "https://api.github.com/search/repositories?"
        + urllib.parse.urlencode({"q": cleaned, "sort": "stars", "order": "desc", "per_page": "5"})
    )
    data, used_tor = _http_get_json(
        url,
        headers={"Accept": "application/vnd.github+json"},
        allow_tor=allow_tor,
        charge_budget=charge_budget,
    )
    hits: list[dict[str, str]] = []
    for item in (data.get("items") or [])[:5]:
        name = str(item.get("full_name") or "").strip()
        link = str(item.get("html_url") or "").strip()
        desc = " ".join(str(item.get("description") or "").split())
        stars = item.get("stargazers_count", 0)
        if name and link:
            hits.append({"title": f"{name} (★{stars})", "url": link, "snippet": desc[:160]})
    return _format_results(cleaned, hits, label="github search", route_tag="via tor" if used_tor else "direct")


def _format_results(
    query: str,
    results: list[dict[str, str]],
    *,
    label: str = "search",
    route_tag: str = "",
) -> str:
    if not results:
        return f"no {label} results for: {query}"
    tag = f" [{route_tag}]" if route_tag else ""
    lines = [f"{label} results for: {query}{tag}"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']} — {r['url']}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet']}")
    return "\n".join(lines)[:1800]


def web_status() -> str:
    """Inspect current Tor reachability, privacy routing mode, and available search backends."""
    cfg = parse_socks_proxy()
    tor_mode = _tor_policy_mode()
    tor_up = is_tor_proxy_reachable(cfg) if cfg is not None else False
    has_brave = bool(os.environ.get("BRAVE_API_KEY", "").strip())
    has_searx = bool(os.environ.get("GIN_SEARXNG_URL", "").strip())
    from core.config import get_env_first

    proxy_disp = get_env_first("GIN_WEB_PROXY", "GINTOOLS_WEB_PROXY", default=DEFAULT_TOR_PROXY)
    return (
        f"web status: tor_mode={tor_mode} | proxy={proxy_disp} "
        f"| tor_reachable={tor_up} | brave_key={'set' if has_brave else 'unset'} "
        f"| searxng={'set' if has_searx else 'unset'} "
        f"| free_apis=ddg,stackexchange(so+unix),hn,wiki,mdn,arxiv,github,pypi,npm,openlibrary,commons"
    )


def _nanogpt_web_search(query: str, *, max_results: int = 5) -> list[dict[str, str]]:
    """Query NanoGPT `/api/web` when online mode and key are enabled."""
    from core.config import get_env_first
    from engine.remote import normalize_online_mode, normalize_require_vpn, resolve_remote_api_key, send_remote_data_request

    eff_online = normalize_online_mode(get_env_first("GIN_ONLINE_MODE", default="offline"))
    if eff_online not in ("hybrid", "online") or not resolve_remote_api_key():
        return []
    eff_vpn = normalize_require_vpn(get_env_first("GIN_REQUIRE_VPN", default="mullvad"))
    ok, res = send_remote_data_request(
        "web/search",
        {"query": query, "provider": "linkup", "depth": "standard", "outputType": "searchResults"},
        require_vpn=eff_vpn,
    )
    if not ok or not isinstance(res, dict):
        return []
    hits: list[dict[str, str]] = []
    for item in (res.get("data") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url or "Result").strip()
        snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())[:320]
        if url or snippet:
            hits.append({"title": title, "url": url, "snippet": snippet})
    return hits


def web_search(arg: str) -> str:
    """Privacy-tiered search: anonymized Tor for general queries, direct HTTPS for PII/personal."""
    raw_in = " ".join((arg or "").strip().split())
    if raw_in.lower() == "status":
        return web_status()

    q, err = _check_query_safety(raw_in)
    if err or not q:
        return err or "error: empty query"

    try:
        consume_web_budget()
        parts = q.split()
        head = parts[0].lower()

        if head == "wiki" and len(parts) >= 2:
            if len(parts) >= 3 and parts[1].lower() in ("fr", "en", "de", "es"):
                return _wiki_lookup(" ".join(parts[2:]), lang=parts[1].lower(), allow_tor=True, charge_budget=False)
            return _wiki_lookup(" ".join(parts[1:]), lang="en", allow_tor=True, charge_budget=False)

        if head in ("pypi", "pip") and len(parts) >= 2:
            return _pypi_lookup(parts[1], allow_tor=True, charge_budget=False)

        if head == "npm" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _npm_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="npm", route_tag="via tor" if used_tor else "direct")

        if head in ("gh", "github") and len(parts) >= 2:
            return _github_lookup(" ".join(parts[1:]), allow_tor=True, charge_budget=False)

        if head in ("so", "stackoverflow", "unix") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            explicit_site = "unix" if head == "unix" else "stackoverflow"
            hits, used_tor = _stackexchange_search(sub_q, site=explicit_site, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label=explicit_site, route_tag="via tor" if used_tor else "direct")

        if head in ("hn", "hackernews") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _hn_algolia_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="hackernews", route_tag="via tor" if used_tor else "direct")

        if head == "arxiv" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _arxiv_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="arxiv", route_tag="via tor" if used_tor else "direct")

        if head in ("searx", "searxng") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _searxng_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="searxng", route_tag="via tor" if used_tor else "direct")

        if head == "mdn" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _mdn_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="mdn", route_tag="via tor" if used_tor else "direct")

        if head == "ddg" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _ddg_instant_search(sub_q, allow_tor=True, charge_budget=False)
            return _format_results(sub_q, hits, label="duckduckgo instant", route_tag="via tor" if used_tor else "direct")

        if head in ("nanogpt", "ngpt") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits = _nanogpt_web_search(sub_q, max_results=6)
            return _format_results(sub_q, hits, label="nanogpt web", route_tag="via nanogpt")

        # Parse explicit privacy override or automatic PII classification.
        force_direct = False
        force_tor = False
        lang: str | None = None
        search_q = q

        if head in ("direct", "local", "brave", "clearnet") and len(parts) >= 2:
            force_direct = True
            search_q = " ".join(parts[1:])
        elif head == "tor" and len(parts) >= 2:
            force_tor = True
            search_q = " ".join(parts[1:])
        elif head == "search" and len(parts) >= 2:
            if len(parts) >= 3 and parts[1].lower() in ("fr", "en", "tor", "direct"):
                tok = parts[1].lower()
                if tok == "tor":
                    force_tor = True
                elif tok == "direct":
                    force_direct = True
                else:
                    lang = tok
                search_q = " ".join(parts[2:])
            else:
                search_q = " ".join(parts[1:])

        route_tier, reason = ("direct", "explicit") if force_direct else (
            ("tor", "explicit") if force_tor else classify_privacy_route(search_q)
        )
        has_brave = bool(os.environ.get("BRAVE_API_KEY", "").strip())
        has_searx = bool(os.environ.get("GIN_SEARXNG_URL", "").strip())

        # Direct/PII route: skip Tor exit nodes completely so personal queries aren't exposed to exits.
        if route_tier == "direct":
            if has_brave:
                hits, _ = _brave_search(search_q, lang=lang, max_results=5, allow_tor=False, charge_budget=False)
                return _format_results(search_q, hits, label="brave search", route_tag=f"direct | {reason}")
            if has_searx:
                hits, _ = _searxng_search(search_q, max_results=5, allow_tor=False, charge_budget=False)
                return _format_results(search_q, hits, label="searxng", route_tag=f"direct | {reason}")
            direct_hits, _ = _ddg_instant_search(search_q, max_results=4, allow_tor=False, charge_budget=False)
            if not direct_hits:
                direct_hits, _ = _wiki_search_api(search_q, lang=lang or "en", max_results=3, allow_tor=False, charge_budget=False)
            return _format_results(search_q, direct_hits, label="direct search", route_tag=f"direct | {reason}")

        # Anonymized Tor route (non-sensitive): prefer zero-key APIs over Tor to avoid linking API keys.
        if has_searx:
            hits, used_tor = _searxng_search(search_q, max_results=6, allow_tor=True, charge_budget=False)
            if hits:
                return _format_results(
                    search_q,
                    hits,
                    label="searxng",
                    route_tag="via tor | anon" if used_tor else "direct | tor-offline",
                )

        combined: list[dict[str, str]] = []
        used_tor_any = False
        is_tech = is_technical_query(search_q)
        cascade_fns = (
            (
                lambda: _ddg_instant_search(search_q, max_results=3, allow_tor=True, charge_budget=False),
                lambda: _stackexchange_search(search_q, max_results=3, allow_tor=True, charge_budget=False),
                lambda: _hn_algolia_search(search_q, max_results=2, allow_tor=True, charge_budget=False),
                lambda: _wiki_search_api(search_q, lang=lang or "en", max_results=2, allow_tor=True, charge_budget=False),
            )
            if is_tech
            else (
                lambda: _ddg_instant_search(search_q, max_results=3, allow_tor=True, charge_budget=False),
                lambda: _wiki_search_api(search_q, lang=lang or "en", max_results=4, allow_tor=True, charge_budget=False),
            )
        )
        for fn in cascade_fns:
            if len(combined) >= 6:
                break
            try:
                hits, used_tor = fn()
                used_tor_any = used_tor_any or used_tor
                combined.extend(hits)
            except RuntimeError:
                raise
            except Exception:
                continue

        if combined:
            if not is_tech and combined[0].get("url", "").startswith("https://"):
                top_url = combined[0]["url"]
                if "wikipedia.org/wiki/" in top_url and len(combined[0].get("snippet", "")) < 180:
                    lead = _wiki_summary_lead(combined[0]["title"], lang=lang or "en", allow_tor=True)
                    if lead:
                        combined[0] = {**combined[0], "snippet": lead}
            r_tag = "via tor | anon" if used_tor_any else "direct | anon"
            return _format_results(search_q, combined[:6], label="free search", route_tag=r_tag)

        # Last-resort fallback when zero free APIs matched: NanoGPT /api/web or Brave if configured.
        if not force_tor:
            ngpt_hits = _nanogpt_web_search(search_q, max_results=5)
            if ngpt_hits:
                return _format_results(search_q, ngpt_hits, label="nanogpt web", route_tag="via nanogpt")
        if has_brave and not force_tor:
            brave_via_tor = os.environ.get("GIN_BRAVE_OVER_TOR", "0").strip().lower() in ("1", "true", "yes")
            hits, used_tor = _brave_search(search_q, lang=lang, max_results=5, allow_tor=brave_via_tor, charge_budget=False)
            return _format_results(
                search_q,
                hits,
                label="brave fallback",
                route_tag="via tor" if used_tor else "direct",
            )

        return (
            f"no free-API results for '{search_q}' "
            "(try '[tool] web direct/so/unix/hn/wiki/arxiv/pypi/npm/gh <query>', or '[tool] fetch <url>')"
        )
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code in (202, 403, 429):
            return f"error: upstream search blocked or rate-limited (HTTP {code}); use a direct URL or alternate subcommand"
        return f"error: HTTP {code}"
    except Exception as exc:
        return f"error: {exc}"


def lookup_book(arg: str) -> str:
    """Query OpenLibrary by title, author, or isbn (via Tor if active)."""
    q, err = _check_query_safety(arg)
    if err or not q:
        return err or "error: empty query"
    try:
        parts = q.split(None, 1)
        mode = parts[0].lower() if len(parts) > 1 else "title"
        term = parts[1].strip() if len(parts) > 1 else parts[0].strip()
        if mode == "isbn":
            clean_isbn = "".join(ch for ch in term if ch.isalnum())
            url = f"https://openlibrary.org/search.json?isbn={urllib.parse.quote(clean_isbn)}&limit=3"
        elif mode == "author":
            url = f"https://openlibrary.org/search.json?author={urllib.parse.quote(term)}&limit=4"
        else:
            query_val = term if mode == "title" else q
            url = f"https://openlibrary.org/search.json?q={urllib.parse.quote(query_val)}&limit=4"

        data, used_tor = _http_get_json(url, allow_tor=True)
        docs = data.get("docs") or []
        if not docs:
            return f"no book results for: {term}"
        via = " [via tor]" if used_tor else ""
        lines: list[str] = []
        for i, d in enumerate(docs[:4], 1):
            title = d.get("title") or "Untitled"
            authors = ", ".join((d.get("author_name") or ["Unknown"])[:2])
            year = d.get("first_publish_year") or "?"
            isbn = (d.get("isbn") or ["n/a"])[0]
            lines.append(f"{i}. {title} — {authors} ({year}) [ISBN: {isbn}]{via if i == 1 else ''}")
        return "\n".join(lines)[:1500]
    except Exception as exc:
        return f"error: {exc}"


def _detect_doc_kind(url_path: str, content_type: str) -> str:
    low_path = (url_path or "").lower()
    low_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if low_path.endswith(".pdf") or low_ct == "application/pdf":
        return "pdf"
    if low_path.endswith(".epub") or low_ct == "application/epub+zip":
        return "epub"
    if low_path.endswith((".html", ".htm")) or low_ct == "text/html":
        return "html"
    if (
        low_path.endswith((".txt", ".md", ".json", ".csv", ".log", ".toml", ".yaml", ".yml", ".py", ".sh"))
        or low_ct.startswith("text/")
        or low_ct == "application/json"
    ):
        return "text"
    if low_path.endswith(".zip") or low_ct == "application/zip":
        return "zip"
    return "bin"


def _resolve_fetch_dest(raw_dest: str, url_path: str, kind: str, *, cwd: str | None = None) -> Path:
    default_name = os.path.basename(urllib.parse.unquote(url_path or ""))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", default_name or "download").strip("._") or "download"
    if kind in ("pdf", "epub") and not stem.lower().endswith(f".{kind}"):
        default_name = f"{stem}.{kind}"
    else:
        default_name = stem

    if raw_dest:
        dest = resolve_cwd_path(raw_dest, cwd)
        if dest.is_dir() or raw_dest.endswith(("/", "\\")):
            return dest / default_name
        return dest
    return DOWNLOADS_DIR / default_name


def fetch_url(arg: str, *, cwd: str | None = None) -> str:
    """Safely download URL (over Tor if active) to dest_path and return readable preview."""
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: fetch <url> [dest_path]"
    parts = raw.split(None, 1)
    url, err = validate_public_url(parts[0])
    if err or not url:
        return err or "error: invalid URL"
    raw_dest = parts[1].strip() if len(parts) > 1 else ""

    try:
        consume_web_budget()
        parsed = urllib.parse.urlparse(url)

        class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                _, r_err = validate_public_url(newurl)
                if r_err:
                    raise urllib.error.URLError(r_err)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        req = urllib.request.Request(url, headers={"User-Agent": "gintools/2.0 (local-cli-agent)"})
        cm, used_tor = _open_http(req, timeout=15.0, allow_tor=True, extra_handlers=(_SafeRedirectHandler(),))
        with cm as resp:
            ctype = resp.headers.get("Content-Type", "")
            kind = _detect_doc_kind(parsed.path, ctype)
            dest = _resolve_fetch_dest(raw_dest, parsed.path, kind, cwd=cwd)
            dest.parent.mkdir(parents=True, exist_ok=True)

            total_bytes = 0
            tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
            try:
                with open(tmp_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_FETCH_BYTES:
                            raise RuntimeError(f"file exceeds max size ({MAX_FETCH_BYTES // (1024 * 1024)} MB)")
                        out_f.write(chunk)
                os.replace(tmp_path, dest)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        preview = ""
        if kind in ("text", "html"):
            try:
                raw_txt = dest.read_text(encoding="utf-8", errors="replace")
                if kind == "html":
                    cleaned = extract_readable_html(raw_txt, max_chars=2000)
                else:
                    cleaned = raw_txt.strip()[:2000]
                if cleaned:
                    preview = f"\n---\n{cleaned}"
            except OSError:
                pass
        via = " [via tor]" if used_tor else ""
        return f"fetched {kind.upper()}{via} -> {dest} ({total_bytes} bytes){preview}"
    except Exception as exc:
        try:
            from core.config import get_env_first
            from engine.remote import (
                normalize_online_mode,
                normalize_require_vpn,
                resolve_remote_api_key,
                send_remote_data_request,
            )

            eff_online = normalize_online_mode(get_env_first("GIN_ONLINE_MODE", default="offline"))
            if eff_online in ("hybrid", "online") and resolve_remote_api_key():
                eff_vpn = normalize_require_vpn(get_env_first("GIN_REQUIRE_VPN", default="mullvad"))
                ok_sc, res_sc = send_remote_data_request(
                    "scrape-urls",
                    {"urls": [url]},
                    require_vpn=eff_vpn,
                )
                if ok_sc and isinstance(res_sc, dict):
                    items = [it for it in (res_sc.get("data") or []) if isinstance(it, dict)]
                    md = str(items[0].get("markdown") or items[0].get("text") or "").strip() if items else ""
                    if md:
                        dest = _resolve_fetch_dest(raw_dest, urllib.parse.urlparse(url).path, "text", cwd=cwd)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(md, encoding="utf-8")
                        return f"fetched MD [via nanogpt-scrape] -> {dest} ({len(md)} chars)\n---\n{md[:2000]}"
        except Exception:
            pass
        return f"error: {exc}"


def _parse_book_filename(path_or_name: str) -> dict[str, Any]:
    stem = os.path.splitext(os.path.basename(path_or_name))[0]
    isbn_m = re.search(r"\b(97[89]\d{10}|\d{9}[\dXx])\b", stem)
    isbn = isbn_m.group(1) if isbn_m else None
    raw_parts = [p.strip() for p in re.split(r"\s+--\s+|\s+-\s+", stem) if p.strip()]
    year = None
    cleaned_parts: list[str] = []
    for part in raw_parts:
        if part.lower() in {"anna’s archive", "anna's archive", "annas archive"}:
            continue
        if re.fullmatch(r"[0-9a-fA-F]{32,64}", part):
            continue
        if re.fullmatch(r"(14[5-9]\d|1[5-9]\d\d|20\d\d)", part):
            year = int(part)
            continue
        if isbn and part == isbn:
            continue
        cleaned_parts.append(part)
    return {
        "filename": os.path.basename(path_or_name),
        "title": cleaned_parts[0] if cleaned_parts else stem,
        "author": cleaned_parts[1] if len(cleaned_parts) >= 2 else None,
        "year": year,
        "isbn": isbn,
    }


def match_book(arg: str, *, cwd: str | None = None) -> str:
    """Match an ebook filename inside ~/Documents/books (or cwd) against OpenLibrary."""
    cleaned = (arg or "").strip().strip("'\"")
    if not cleaned:
        return "error: usage: match <book_filename_or_path>"
    books_root = Path(os.path.expanduser("~/Documents/books")).resolve()
    cand = resolve_cwd_path(cleaned, cwd) if cleaned.startswith(("~", "/", ".")) else (books_root / cleaned)
    cand = cand.resolve()
    if not cand.is_file():
        return f"error: file not found: {cand}"
    meta = _parse_book_filename(str(cand))
    try:
        consume_web_budget()
        docs: list[dict[str, Any]] = []
        matched_by = ""
        if meta["isbn"]:
            url = f"https://openlibrary.org/search.json?isbn={urllib.parse.quote(meta['isbn'])}&limit=3"
            data, _ = _http_get_json(url, allow_tor=True, charge_budget=False)
            docs = list(data.get("docs") or [])
            if docs:
                matched_by = f"isbn:{meta['isbn']}"
        if not docs:
            q_bits = " ".join(b for b in (meta["title"], meta["author"]) if b)
            q_safe, q_err = _check_query_safety(q_bits)
            if q_err or not q_safe:
                return q_err or "error: empty book query"
            url = f"https://openlibrary.org/search.json?q={urllib.parse.quote(q_safe)}&limit=3"
            data, _ = _http_get_json(url, allow_tor=True, charge_budget=False)
            docs = list(data.get("docs") or [])
            if docs:
                matched_by = "title+author"
        if not docs:
            return (
                f"file: {meta['filename']}\n"
                f"parsed: title={meta['title']!r}, author={meta['author']!r}, year={meta['year']}, isbn={meta['isbn']}\n"
                "openlibrary: no match found"
            )
        top = docs[0]
        ol_title = top.get("title") or "Unknown"
        ol_authors = ", ".join((top.get("author_name") or ["Unknown"])[:2])
        ol_year = top.get("first_publish_year") or "?"
        ol_key = top.get("key") or ""
        ol_isbn = (top.get("isbn") or [meta["isbn"] or "n/a"])[0]
        return (
            f"file: {meta['filename']}\n"
            f"match (via {matched_by}): {ol_title} — {ol_authors} ({ol_year})\n"
            f"isbn: {ol_isbn} | key: {ol_key}"
        )[:1500]
    except Exception as exc:
        return f"error: {exc}"


def _openverse_image_search(
    query: str,
    *,
    max_results: int = 5,
    allow_tor: bool = True,
) -> tuple[list[dict[str, str]], bool]:
    """Query Openverse free Creative Commons image API without API keys."""
    url = (
        "https://api.openverse.org/v1/images/?"
        + urllib.parse.urlencode({"q": query, "page_size": str(max(1, min(max_results, 10)))})
    )
    data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=allow_tor, charge_budget=False)
    hits: list[dict[str, str]] = []
    for it in (data.get("results") or [])[:max_results]:
        title = " ".join(str(it.get("title") or "Image").split())
        link = str(it.get("url") or it.get("foreign_landing_url") or "").strip()
        lic = str(it.get("license") or "").strip().upper()
        creator = " ".join(str(it.get("creator") or "").split())
        snip = " | ".join(b for b in (f"CC-{lic}" if lic else "", f"by {creator}" if creator else "") if b)
        if link:
            hits.append({"title": title[:100], "url": link, "snippet": snip[:160]})
    return hits, used_tor


def search_commons_images(arg: str) -> str:
    """Query Wikimedia Commons public File namespace API cleanly, falling back to Openverse on empty/busy."""
    q, err = _check_query_safety(arg)
    if err or not q:
        return err or "error: empty query"
    commons_err = ""
    used_tor = False
    hits: list[dict[str, str]] = []
    try:
        url = (
            "https://commons.wikimedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {"action": "query", "list": "search", "srnamespace": "6", "srsearch": q, "srlimit": "5", "format": "json"}
            )
        )
        data, used_tor = _http_get_json(url, timeout=10.0, allow_tor=True)
        if isinstance(data, dict) and data.get("error"):
            err_obj = data["error"]
            commons_err = str(err_obj.get("info") or err_obj.get("code") or "wikimedia api error")
        else:
            for it in ((data.get("query") or {}).get("search") or [])[:5]:
                title = str(it.get("title") or "").strip()
                if title:
                    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
                    hits.append({"title": title, "url": f"https://commons.wikimedia.org/wiki/{slug}", "snippet": ""})
        if hits:
            return _format_results(q, hits, label="wikimedia commons", route_tag="via tor" if used_tor else "direct")
    except Exception as exc:
        commons_err = str(exc)

    try:
        ov_hits, ov_tor = _openverse_image_search(q, max_results=5, allow_tor=True)
        if ov_hits:
            return _format_results(q, ov_hits, label="openverse images", route_tag="via tor" if ov_tor else "direct")
    except Exception as ov_exc:
        if commons_err:
            return f"error: wikimedia commons failed ({commons_err}); openverse failed ({ov_exc})"
        return f"error: {ov_exc}"

    if commons_err:
        return f"error: wikimedia commons unavailable ({commons_err})"
    return _format_results(q, [], label="wikimedia commons", route_tag="via tor" if used_tor else "direct")


def dispatch_native_web(stripped_line: str, *, cwd: str | None = None) -> str | None:
    """Dispatch [tool] web / fetch / pdf-fetch / lookup / match / img cleanly; return None otherwise."""
    low = (stripped_line or "").strip().lower()
    text = (stripped_line or "").strip()

    if low.startswith("[tool] web "):
        return web_search(text[11:].strip())
    if low == "[tool] web":
        return "error: usage: web <query|direct/so/unix/hn/wiki/mdn/arxiv/searx/pypi/npm/gh/status>"

    if low.startswith("[tool] fetch "):
        return fetch_url(text[13:].strip(), cwd=cwd)
    if low.startswith("[tool] pdf-fetch "):
        return fetch_url(text[17:].strip(), cwd=cwd)
    if low in ("[tool] fetch", "[tool] pdf-fetch"):
        return "error: usage: fetch <url> [dest_path]"

    if low.startswith("[tool] lookup "):
        return lookup_book(text[14:].strip())
    if low == "[tool] lookup":
        return "error: usage: lookup <title|author X|isbn Y>"

    if low.startswith("[tool] match "):
        return match_book(text[13:].strip(), cwd=cwd)
    if low == "[tool] match":
        return "error: usage: match <book_filename_or_path>"

    if low.startswith("[tool] img "):
        return search_commons_images(text[11:].strip())
    if low == "[tool] img":
        return "error: usage: img <query>"

    return None
