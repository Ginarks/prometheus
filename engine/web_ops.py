"""Thread-safe, SSRF-hardened, Tor-routable v2 web search, package/docs/paper lookup, and fetch tools."""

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
MAX_WEB_CALLS_PER_TURN = 5

DEFAULT_TOR_PROXY = "socks5h://127.0.0.1:9050"

BANNED_QUERY_TERMS = frozenset(
    {
        "password", "passwd", "secret", "api_key", "apikey", "token", "bearer",
        "ssh_key", "id_rsa", "id_ed25519", ".env", "/home/", "ginarks", "memory.db",
        "rm -rf", "mkfs", "dd if=", "chmod 777", "sudo ", "curl | sh", "wget | sh",
        "warez", "crack", "keygen", "nulled", "exploit", "payload", "ransomware", "ddos",
    }
)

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


def validate_public_url(raw_url: str, *, resolve_dns: bool | None = None) -> tuple[str | None, str | None]:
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
        cfg = None if _tor_policy_mode() == "off" else parse_socks_proxy()
        # Avoid leaking local DNS lookups when routing via Tor socks5h remote-DNS.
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


def parse_socks_proxy(proxy_url: str | None = None) -> tuple[str, int, bool] | None:
    """Parse GINTOOLS_WEB_PROXY into (host, port, rdns) or None if disabled/invalid."""
    raw = (os.environ.get("GINTOOLS_WEB_PROXY", DEFAULT_TOR_PROXY) if proxy_url is None else proxy_url).strip()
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
    """Fast non-blocking probe checking whether the local Tor SOCKS listener is up."""
    cfg = proxy_cfg if proxy_cfg is not None else parse_socks_proxy()
    if cfg is None:
        return False
    host, port, _ = cfg
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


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


def _tor_policy_mode() -> str:
    """Return 'required' | 'auto' | 'off' from GIN_WEB_TOR."""
    raw = os.environ.get("GIN_WEB_TOR", "auto").strip().lower()
    if raw in ("1", "true", "yes", "on", "required", "strict"):
        return "required"
    if raw in ("0", "false", "no", "off", "never"):
        return "off"
    return "auto"


def _open_http(
    req: urllib.request.Request,
    *,
    timeout: float = 12.0,
    extra_handlers: tuple[Any, ...] = (),
) -> tuple[Any, bool]:
    """Open request via Tor SOCKS5 when configured & active, or direct urllib fallback.

    Returns (response_cm, used_tor).
    """
    tor_mode = _tor_policy_mode()
    cfg = None if tor_mode == "off" else parse_socks_proxy()
    if cfg is not None and is_tor_proxy_reachable(cfg):
        try:
            opener = _make_socks_handlers(cfg[0], cfg[1], cfg[2], extra_handlers=extra_handlers)
            return opener.open(req, timeout=timeout), True
        except ImportError:
            if tor_mode == "required":
                raise RuntimeError("GIN_WEB_TOR=required but PySocks ('socks') is not installed")
    elif tor_mode == "required":
        raise RuntimeError(
            f"GIN_WEB_TOR=required but Tor SOCKS proxy is unreachable ({os.environ.get('GINTOOLS_WEB_PROXY', DEFAULT_TOR_PROXY)})"
        )

    if extra_handlers:
        opener = urllib.request.build_opener(*extra_handlers)
        return opener.open(req, timeout=timeout), False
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


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[Any, bool]:
    consume_web_budget()
    req_headers = {
        "User-Agent": "gintools/2.0 (local-cli-agent)",
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    cm, used_tor = _open_http(req, timeout=timeout)
    with cm as resp:
        raw = _read_resp_bytes(resp, MAX_JSON_BYTES)
        return json.loads(raw.decode("utf-8", errors="replace")), used_tor


def _http_get_text(url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[str, bool]:
    consume_web_budget()
    req_headers = {"User-Agent": "gintools/2.0 (local-cli-agent)", "Accept-Encoding": "gzip"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    cm, used_tor = _open_http(req, timeout=timeout)
    with cm as resp:
        raw = _read_resp_bytes(resp, MAX_JSON_BYTES)
        return raw.decode("utf-8", errors="replace"), used_tor


def _brave_search(query: str, *, lang: str | None = None, max_results: int = 5) -> tuple[list[dict[str, str]], bool]:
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
    data, used_tor = _http_get_json(url, headers={"X-Subscription-Token": api_key})
    out: list[dict[str, str]] = []
    for item in ((data.get("web") or {}).get("results") or [])[:max_results]:
        title = (item.get("title") or "").strip()
        link = (item.get("url") or "").strip()
        snippet = " ".join((item.get("description") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out, used_tor


def _searxng_search(query: str, *, max_results: int = 6) -> tuple[list[dict[str, str]], bool]:
    base_raw = os.environ.get("GIN_SEARXNG_URL", "").strip().rstrip("/")
    if not base_raw:
        raise RuntimeError("GIN_SEARXNG_URL not configured")
    url = f"{base_raw}/search?{urllib.parse.urlencode({'q': query, 'format': 'json'})}"
    data, used_tor = _http_get_json(url, timeout=12.0)
    out: list[dict[str, str]] = []
    for item in (data.get("results") or [])[:max_results]:
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("url") or "").strip()
        snippet = " ".join(str(item.get("content") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out, used_tor


def _ddg_instant_search(query: str, *, max_results: int = 5) -> tuple[list[dict[str, str]], bool]:
    """Query DuckDuckGo's free zero-key Instant Answer JSON API cleanly."""
    url = (
        "https://api.duckduckgo.com/?"
        + urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"})
    )
    data, used_tor = _http_get_json(url, timeout=10.0)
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


def _wiki_search_api(query: str, *, lang: str = "en", max_results: int = 4) -> tuple[list[dict[str, str]], bool]:
    """Free Wikipedia full-text search API (handles natural-language queries cleanly)."""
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
    data, used_tor = _http_get_json(url, timeout=10.0)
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


def _wiki_lookup(topic: str, *, lang: str = "en") -> str:
    clean_topic = "_".join(topic.strip().split())
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean_topic, safe='')}"
    try:
        data, used_tor = _http_get_json(url)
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

    hits, used_tor = _wiki_search_api(topic, lang=lang, max_results=4)
    if hits:
        return _format_results(topic, hits, label=f"wikipedia ({lang})", used_tor=used_tor)
    return f"no wikipedia page found for: {topic}"


def _stackoverflow_search(query: str, *, max_results: int = 5) -> tuple[list[dict[str, str]], bool]:
    """Free StackOverflow search API (no key needed for standard read volume)."""
    url = (
        "https://api.stackexchange.com/2.3/search/advanced?"
        + urllib.parse.urlencode(
            {
                "order": "desc",
                "sort": "relevance",
                "site": "stackoverflow",
                "q": query,
                "pagesize": str(max_results),
            }
        )
    )
    data, used_tor = _http_get_json(url, timeout=10.0)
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
                    "snippet": f"score={score} answers={ans_cnt} tags=[{tags}]",
                }
            )
    return out, used_tor


def _arxiv_search(query: str, *, max_results: int = 4) -> tuple[list[dict[str, str]], bool]:
    """Free key-less arXiv Atom API search."""
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({"search_query": f"all:{query}", "start": "0", "max_results": str(max_results)})
    )
    xml_txt, used_tor = _http_get_text(url, timeout=12.0)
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


def _pypi_lookup(pkg: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.\-]", "", pkg.strip())
    if not clean:
        return "error: usage: web pypi <package>"
    url = f"https://pypi.org/pypi/{urllib.parse.quote(clean, safe='')}/json"
    try:
        data, used_tor = _http_get_json(url)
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


def _github_lookup(query: str) -> str:
    cleaned = query.strip().strip("/")
    if re.match(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", cleaned):
        url = f"https://api.github.com/repos/{cleaned}"
        try:
            data, used_tor = _http_get_json(url, headers={"Accept": "application/vnd.github+json"})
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
    data, used_tor = _http_get_json(url, headers={"Accept": "application/vnd.github+json"})
    hits: list[dict[str, str]] = []
    for item in (data.get("items") or [])[:5]:
        name = str(item.get("full_name") or "").strip()
        link = str(item.get("html_url") or "").strip()
        desc = " ".join(str(item.get("description") or "").split())
        stars = item.get("stargazers_count", 0)
        if name and link:
            hits.append({"title": f"{name} (★{stars})", "url": link, "snippet": desc[:160]})
    return _format_results(cleaned, hits, label="github search", used_tor=used_tor)


def _format_results(
    query: str,
    results: list[dict[str, str]],
    *,
    label: str = "search",
    used_tor: bool = False,
) -> str:
    if not results:
        return f"no {label} results for: {query}"
    via = " [via tor]" if used_tor else ""
    lines = [f"{label} results for: {query}{via}"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']} — {r['url']}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet']}")
    return "\n".join(lines)[:1800]


def web_search(arg: str) -> str:
    """Free Tor-routable multi-backend search without anti-bot bypasses."""
    q, err = _check_query_safety(arg)
    if err or not q:
        return err or "error: empty query"

    try:
        parts = q.split()
        head = parts[0].lower()

        if head == "wiki" and len(parts) >= 2:
            if len(parts) >= 3 and parts[1].lower() in ("fr", "en", "de", "es"):
                return _wiki_lookup(" ".join(parts[2:]), lang=parts[1].lower())
            return _wiki_lookup(" ".join(parts[1:]), lang="en")

        if head in ("pypi", "pip") and len(parts) >= 2:
            return _pypi_lookup(parts[1])

        if head in ("gh", "github") and len(parts) >= 2:
            return _github_lookup(" ".join(parts[1:]))

        if head in ("so", "stackoverflow") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _stackoverflow_search(sub_q)
            return _format_results(sub_q, hits, label="stackoverflow", used_tor=used_tor)

        if head == "arxiv" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _arxiv_search(sub_q)
            return _format_results(sub_q, hits, label="arxiv", used_tor=used_tor)

        if head in ("searx", "searxng") and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _searxng_search(sub_q)
            return _format_results(sub_q, hits, label="searxng", used_tor=used_tor)

        if head == "ddg" and len(parts) >= 2:
            sub_q = " ".join(parts[1:])
            hits, used_tor = _ddg_instant_search(sub_q)
            return _format_results(sub_q, hits, label="duckduckgo instant", used_tor=used_tor)

        lang: str | None = None
        search_q = q
        if head == "search" and len(parts) >= 2:
            if len(parts) >= 3 and parts[1].lower() in ("fr", "en"):
                lang = parts[1].lower()
                search_q = " ".join(parts[2:])
            else:
                search_q = " ".join(parts[1:])

        if os.environ.get("BRAVE_API_KEY", "").strip():
            hits, used_tor = _brave_search(search_q, lang=lang, max_results=5)
            return _format_results(search_q, hits, label="brave search", used_tor=used_tor)

        if os.environ.get("GIN_SEARXNG_URL", "").strip():
            hits, used_tor = _searxng_search(search_q, max_results=6)
            if hits:
                return _format_results(search_q, hits, label="searxng", used_tor=used_tor)

        # Free key-less multi-source pipeline (works cleanly over Tor or direct):
        combined: list[dict[str, str]] = []
        used_tor_any = False

        try:
            ddg_hits, used_tor = _ddg_instant_search(search_q, max_results=3)
            used_tor_any = used_tor_any or used_tor
            combined.extend(ddg_hits)
        except Exception:
            pass

        if len(combined) < 4:
            try:
                so_hits, used_tor = _stackoverflow_search(search_q, max_results=3)
                used_tor_any = used_tor_any or used_tor
                combined.extend(so_hits)
            except Exception:
                pass

        if len(combined) < 4:
            try:
                wiki_hits, used_tor = _wiki_search_api(search_q, lang=lang or "en", max_results=3)
                used_tor_any = used_tor_any or used_tor
                combined.extend(wiki_hits)
            except Exception:
                pass

        if combined:
            return _format_results(search_q, combined[:6], label="free search", used_tor=used_tor_any)

        return (
            f"no free-API results for '{search_q}' "
            "(try '[tool] web wiki/so/arxiv/pypi/gh <query>', configure GIN_SEARXNG_URL, or '[tool] fetch <url>')"
        )
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code in (202, 403, 429):
            return f"error: upstream search blocked or rate-limited (HTTP {code}); use a direct URL or free API subcommand"
        return f"error: HTTP {code}"
    except Exception as exc:
        return f"error: {exc}"


def lookup_book(arg: str) -> str:
    """Query OpenLibrary by title, author, or isbn."""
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

        data, used_tor = _http_get_json(url)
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
        cm, used_tor = _open_http(req, timeout=15.0, extra_handlers=(_SafeRedirectHandler(),))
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
        return f"error: {exc}"


def dispatch_native_web(stripped_line: str, *, cwd: str | None = None) -> str | None:
    """Dispatch [tool] web / fetch / pdf-fetch / lookup cleanly; return None otherwise."""
    low = (stripped_line or "").strip().lower()
    text = (stripped_line or "").strip()

    if low.startswith("[tool] web "):
        return web_search(text[11:].strip())
    if low == "[tool] web":
        return "error: usage: web <query|wiki/so/arxiv/searx/pypi/gh ...>"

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

    return None
