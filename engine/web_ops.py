"""Thread-safe, SSRF-hardened, policy-compliant v2 web search, package/docs lookup, and fetch tools."""

from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from core.state import DATA_DIR
from engine.fs_ops import resolve_cwd_path

DOWNLOADS_DIR = DATA_DIR / "downloads"
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_HTML_BYTES = 256 * 1024
MAX_FETCH_BYTES = 25 * 1024 * 1024
MAX_WEB_CALLS_PER_TURN = 4

BANNED_QUERY_TERMS = frozenset(
    {
        "password", "passwd", "secret", "api_key", "apikey", "token", "bearer",
        "ssh_key", "id_rsa", "id_ed25519", ".env", "/home/", "ginarks", "memory.db",
        "rm -rf", "mkfs", "dd if=", "chmod 777", "sudo ", "curl | sh", "wget | sh",
        "warez", "crack", "keygen", "nulled", "exploit", "payload", "ransomware", "ddos",
    }
)

_RISKY_PII_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"),
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}[A-Z0-9]{2}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b\d{1,5}\s+[A-Za-z]+\s+(?:st|street|ave|avenue|rd|road|blvd)\b", re.IGNORECASE),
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
    """Extract clean readable text & title while skipping scripts, styles, nav, and head tags."""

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
    # CGNAT 100.64.0.0/10
    if isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network("100.64.0.0/10"):
        return True
    return False


def validate_public_url(raw_url: str, *, resolve_dns: bool = True) -> tuple[str | None, str | None]:
    """Validate HTTP(S) URL against localhost/private IPs and optional DNS resolution."""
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

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except OSError:
            return cleaned, None
        for _fam, _type, _proto, _canon, sockaddr in infos:
            ip_val = sockaddr[0]
            if _is_forbidden_ip(ip_val):
                return None, f"error: host '{host}' resolves to blocked IP ({ip_val})"

    return cleaned, None


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0) -> Any:
    consume_web_budget()
    req_headers = {"User-Agent": "gintools/2.0 (local-cli-agent)", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise RuntimeError("JSON response exceeds max size (8 MB)")
        return json.loads(raw.decode("utf-8", errors="replace"))


def _brave_search(query: str, *, lang: str | None = None, max_results: int = 5) -> list[dict[str, str]]:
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
    data = _http_get_json(url, headers={"X-Subscription-Token": api_key})
    out: list[dict[str, str]] = []
    for item in ((data.get("web") or {}).get("results") or [])[:max_results]:
        title = (item.get("title") or "").strip()
        link = (item.get("url") or "").strip()
        snippet = " ".join((item.get("description") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out


def _wiki_lookup(topic: str, *, lang: str = "en") -> str:
    clean_topic = "_".join(topic.strip().split())
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean_topic, safe='')}"
    try:
        data = _http_get_json(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return f"no wikipedia page found for: {topic}"
        raise
    title = data.get("title") or topic
    extract = (data.get("extract") or "").strip()
    if not extract:
        return f"no wiki summary for: {topic}"
    page_url = ((data.get("content_urls") or {}).get("desktop") or {}).get("page") or ""
    suffix = f"\nurl: {page_url}" if page_url else ""
    return f"{title} ({lang}): {extract}{suffix}"[:1800]


def _pypi_lookup(pkg: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.\-]", "", pkg.strip())
    if not clean:
        return "error: usage: web pypi <package>"
    url = f"https://pypi.org/pypi/{urllib.parse.quote(clean, safe='')}/json"
    try:
        data = _http_get_json(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return f"pypi package not found: {clean}"
        raise
    info = data.get("info") or {}
    name = info.get("name") or clean
    ver = info.get("version") or "?"
    req_py = info.get("requires_python") or "-"
    summ = " ".join(str(info.get("summary") or "").split())
    home = info.get("home_page") or info.get("project_url") or ""
    return f"{name}=={ver} (requires-python: {req_py})\n{summ}\n{home}".strip()[:1500]


def _github_repo_lookup(repo: str) -> str:
    cleaned = repo.strip().strip("/")
    if not re.match(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", cleaned):
        return "error: usage: web gh <owner/repo>"
    url = f"https://api.github.com/repos/{cleaned}"
    try:
        data = _http_get_json(url, headers={"Accept": "application/vnd.github+json"})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return f"github repo not found: {cleaned}"
        raise
    desc = " ".join(str(data.get("description") or "").split())
    stars = data.get("stargazers_count", 0)
    lang = data.get("language") or "-"
    lic = ((data.get("license") or {}).get("spdx_id")) or "-"
    branch = data.get("default_branch") or "main"
    return (
        f"{data.get('full_name', cleaned)} (★{stars} | {lang} | license={lic} | branch={branch})\n"
        f"{desc}\n{data.get('html_url', '')}"
    ).strip()[:1500]


def _format_results(query: str, results: list[dict[str, str]], label: str = "search") -> str:
    if not results:
        return f"no {label} results for: {query}"
    lines = [f"{label} results for: {query}"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']} — {r['url']}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet']}")
    return "\n".join(lines)[:1800]


def web_search(arg: str) -> str:
    """Clean v2 web/docs/package search without anti-bot bypasses."""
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
            return _github_repo_lookup(parts[1])

        lang: str | None = None
        search_q = q
        if head == "search" and len(parts) >= 2:
            if len(parts) >= 3 and parts[1].lower() in ("fr", "en"):
                lang = parts[1].lower()
                search_q = " ".join(parts[2:])
            else:
                search_q = " ".join(parts[1:])

        api_key = os.environ.get("BRAVE_API_KEY", "").strip()
        if api_key:
            hits = _brave_search(search_q, lang=lang, max_results=5)
            return _format_results(search_q, hits, label="brave search")

        # Compliant non-API fallback: try Wikipedia summary cleanly without scraping anti-bot gates.
        wiki_res = _wiki_lookup(search_q, lang=lang or "en")
        if not wiki_res.startswith("no wikipedia page found"):
            return wiki_res
        return (
            f"search unavailable without BRAVE_API_KEY for '{search_q}' "
            "(use '[tool] web wiki <topic>', '[tool] web pypi <pkg>', '[tool] web gh <owner/repo>', "
            "or '[tool] fetch <url>')"
        )
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code in (202, 403, 429):
            return f"error: upstream search blocked or rate-limited (HTTP {code}); use a direct URL or API"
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

        data = _http_get_json(url)
        docs = data.get("docs") or []
        if not docs:
            return f"no book results for: {term}"
        lines: list[str] = []
        for i, d in enumerate(docs[:4], 1):
            title = d.get("title") or "Untitled"
            authors = ", ".join((d.get("author_name") or ["Unknown"])[:2])
            year = d.get("first_publish_year") or "?"
            isbn = (d.get("isbn") or ["n/a"])[0]
            lines.append(f"{i}. {title} — {authors} ({year}) [ISBN: {isbn}]")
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
    """Safely download URL to dest_path (relative to cwd) and return readable text preview."""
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

        opener = urllib.request.build_opener(_SafeRedirectHandler())
        req = urllib.request.Request(url, headers={"User-Agent": "gintools/2.0 (local-cli-agent)"})
        with opener.open(req, timeout=15) as resp:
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
        return f"fetched {kind.upper()} -> {dest} ({total_bytes} bytes){preview}"
    except Exception as exc:
        return f"error: {exc}"


def dispatch_native_web(stripped_line: str, *, cwd: str | None = None) -> str | None:
    """Dispatch [tool] web / fetch / pdf-fetch / lookup cleanly; return None otherwise."""
    low = (stripped_line or "").strip().lower()
    text = (stripped_line or "").strip()

    if low.startswith("[tool] web "):
        return web_search(text[11:].strip())
    if low == "[tool] web":
        return "error: usage: web <query|wiki topic|pypi pkg|gh owner/repo>"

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
