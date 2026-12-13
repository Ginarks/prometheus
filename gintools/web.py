import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request

import ssl
from .files import _x

BANNED_QUERY_TERMS = {
    "password", "passwd", "secret", "api_key", "apikey", "token", "bearer",
    "ssh_key", "id_rsa", "id_ed25519", ".env", "/home/", "ginarks", "memory.db",
    "rm -rf", "mkfs", "dd if=", "chmod 777", "sudo ", "curl | sh", "wget | sh",
    "warez", "crack", "keygen", "nulled", "exploit", "payload", "ransomware", "ddos",
}

_WEB_CALLS_THIS_TURN = 0
MAX_WEB_CALLS_PER_TURN = 3
TOR_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0"
SEARXNG_URL = "http://127.0.0.1:8888"
_re = re
Q = '"'


def reset_web_budget():
    global _WEB_CALLS_THIS_TURN
    _WEB_CALLS_THIS_TURN = 0

def _searxng_search(query, max_results=5, lang=None):
	"""Query local SearXNG instance (Tor-routed, anonymous)."""
	import json
	import urllib.request
	params = urllib.parse.urlencode({"q": query, "format": "json"})
	if lang:
		params += f"&lang={lang}"
	url = f"{SEARXNG_URL}/search?{params}"
	req = urllib.request.Request(url, headers={"User-Agent": TOR_UA})
	with urllib.request.urlopen(req, timeout=20) as resp:
		data = json.loads(resp.read().decode("utf-8", errors="replace"))
	results = []
	for r in data.get("results", [])[:max_results]:
		results.append({
			"title": r.get("title", ""),
			"url": r.get("url", ""),
			"snippet": r.get("content", ""),
		})
	return results


def _check_query_safety(q):
    cleaned = " ".join((q or "").strip().split())
    if not cleaned:
        return None, "error: empty query"
    if len(cleaned) > 160:
        return None, "error: query too long (max 160 chars)"
    low = cleaned.lower()
    for term in BANNED_QUERY_TERMS:
        if re.search(r"(?<![a-z0-9_])" + re.escape(term.lower()) + r"(?![a-z0-9_])", low):
            return None, f"error: blocked query term ({term})"
    return cleaned, None


def _classify_risk(query):
    """Classify query risk: 'tor' for anonymous, 'clearnet' for personal identifiers."""
    risky_patterns = [
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        r'\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}[A-Z0-9]{2}\b',
        r'\b\d{3}-\d{2}-\d{4}\b',
        r'\b\d{1,5}\s+[A-Za-z]+\s+(?:st|street|ave|avenue|rd|road|blvd)\b',
    ]
    for pattern in risky_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            return "clearnet"
    return "tor"


def _consume_web_budget():
    global _WEB_CALLS_THIS_TURN
    if _WEB_CALLS_THIS_TURN >= MAX_WEB_CALLS_PER_TURN:
        raise RuntimeError(f"lookup limit reached ({MAX_WEB_CALLS_PER_TURN}/turn)")
    _WEB_CALLS_THIS_TURN += 1


MAX_JSON_BYTES = 8 * 1024 * 1024


def _http_get_json(url, headers=None, timeout=8):
    _consume_web_budget()
    req_headers = {"User-Agent": "gintools/1.0 (local-cli-agent)"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise RuntimeError("JSON response exceeds max size (8 MB)")
        return json.loads(raw.decode("utf-8", errors="replace"))


def _brave_search(query, lang=None, max_results=5):
    api_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BRAVE_API_KEY not set")

    params = {"q": query, "count": max(1, min(max_results, 10))}
    if lang == "fr":
        params["search_lang"] = "fr"
        params["country"] = "FR"
    elif lang == "en":
        params["search_lang"] = "en"
        params["country"] = "US"

    url = f"https://api.search.brave.com/res/v1/web/search?{urllib.parse.urlencode(params)}"
    data = _http_get_json(
        url,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
    )
    out = []
    for item in ((data.get("web") or {}).get("results") or [])[:max_results]:
        title = (item.get("title") or "").strip()
        link = (item.get("url") or "").strip()
        snippet = " ".join((item.get("description") or "").split())
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out


def _format_search_results(query, results):
	if not results:
		return f"no search results for: {query}"
	lines = [f"search results for: {query}"]
	for i, r in enumerate(results, 1):
		lines.append(f"{i}. {r[chr(116)+chr(105)+chr(116)+chr(108)+chr(101)]} — {r[chr(117)+chr(114)+chr(108)]}")
		if r.get("snippet"):
			lines.append(f" {r[chr(115)+chr(110)+chr(105)+chr(112)+chr(112)+chr(101)+chr(116)]}")
	return "\n".join(lines)[:1800]


def _tor_opener():
	"""Build a urllib opener that routes through the Tor SOCKS5 proxy."""
	proxy = os.environ.get("GINTOOLS_WEB_PROXY", "socks5h://127.0.0.1:9050").strip()
	if not proxy:
		return None
	scheme, _, addr = proxy.partition("://")
	if scheme not in ("socks5h", "socks5"):
		return None
	host, _, port = addr.partition(":")
	try:
		import socks
	except ImportError:
		return None
	return socks.socksocket(socks.AF_INET, socks.SOCKS5, rdns=True, proxy_addr=(host, int(port or 9050)))


def _dechunk(body):
	"""Decode chunked transfer-encoding body."""
	out = []
	while body:
		idx = body.find("\r\n")
		if idx < 0:
			break
		try:
			size = int(body[:idx].split(";", 1)[0], 16)
		except ValueError:
			break
		if size == 0:
			break
		out.append(body[idx + 2:idx + 2 + size])
		body = body[idx + 2 + size:]
		if body.startswith("\r\n"):
			body = body[2:]
	return "".join(out)

def _rotate_tor_circuit():
    """Rotate Tor circuit via control port (9051). Returns True on success."""
    import socket as _sock
    try:
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        s.settimeout(5)
        s.connect(("127.0.0.1", 9051))
        s.sendall(b"AUTHENTICATE\r\n")
        import time
        time.sleep(0.2)
        s.recv(4096)  # read auth response
        s.sendall(b"SIGNAL NEWNYM\r\n")
        time.sleep(0.2)
        s.recv(4096)  # read signal response
        s.close()
        return True
    except Exception:
        return False


def _ddg_search_tor(query, max_results=5, rotate=False):
	# Scrape html.duckduckgo.com via Tor. DDG may return a 202 image-challenge
	# instead of results; solve it by POSTing the form back with cookies echoed.
	import socks
	import socket as _socket
	import time
	if rotate:
		_rotate_tor_circuit()
		time.sleep(1)  # Let circuit settle
	params = urllib.parse.urlencode({"q": query, "kl": "wt-wt"})
	proxy = os.environ.get("GINTOOLS_WEB_PROXY", "socks5h://127.0.0.1:9050").strip()
	_scheme, _, addr = proxy.partition("://")
	host, _, port = addr.partition(":")
	if _scheme not in ("socks5h", "socks5") or not host:
		host, port = "127.0.0.1", "9050"
	port = int(port or 9050)
	crlf = "\r\n"

	def connect(target, timeout=15):
		s = socks.socksocket(_socket.AF_INET, _socket.SOCK_STREAM)
		s.settimeout(timeout)
		s.setproxy(socks.PROXY_TYPE_SOCKS5, host, port, rdns=True)
		s.connect((target, 443))
		return ssl.create_default_context().wrap_socket(s, server_hostname=target)

	def fetch(target, path, method="GET", post="", referer="", cookie=""):
		ts = connect(target)
		hdr = ("Host: " + target + crlf + "User-Agent: " + TOR_UA + crlf +
			"Accept: text/html,image/jpeg,*/*" + crlf +
			"Accept-Language: en-US,en;q=0.9" + crlf + "Connection: close" + crlf)
		if referer:
			hdr += "Referer: " + referer + crlf
		if cookie:
			hdr += "Cookie: " + cookie + crlf
		if post:
			hdr += ("Content-Type: application/x-www-form-urlencoded" + crlf +
				"Content-Length: " + str(len(post.encode())) + crlf)
		hdr += crlf
		req = method + " " + path + " HTTP/1.1" + crlf + hdr + post
		ts.sendall(req.encode())
		resp = b""
		while True:
			chunk = ts.recv(65536)
			if not chunk:
				break
			resp += chunk
		ts.close()
		raw = resp.decode("utf-8", errors="replace")
		sep = raw.find("\r\n\r\n")
		headers = raw[:sep] if sep >= 0 else ""
		body = raw[sep + 4:] if sep >= 0 else raw
		if "transfer-encoding: chunked" in headers.lower():
			body = _dechunk(body)
		return headers, body

	html = ""
	cookie_header = ""
	for attempt in range(6):
		headers, html = fetch("html.duckduckgo.com", "/html/?" + params, cookie=cookie_header)
		if "result__a" in html:
			break
		if "challenge-form" in html:
			fm = _re.search(r'<form id="challenge-form" action="([^"]+)" method="POST">(.*?)</form>', html, _re.S)
			if not fm:
				time.sleep(1.0)
				continue
			action, inner = fm.group(1), fm.group(2)
			cm = _re.search(r'name="ct" value="([^"]*)"', inner)
			ct = cm.group(1) if cm else ""
			hashes = _re.findall(r'name="image-check_([0-9a-f]+)"', inner)
			cookies = []
			for line in headers.split(crlf):
				low = line.lower().strip()
				if low.startswith("set-cookie:"):
					part = line.split(";", 1)[0]
					idx = part.lower().find("set-cookie:")
					part = part[idx + len("set-cookie:"):].strip()
					if part:
						cookies.append(part)
			cookie_header = "; ".join(cookies)
			fields = [("ct", ct)]
			for h in hashes:
				fields.append(("image-check_" + h, "on"))
			post = urllib.parse.urlencode(fields)
			path = action
			if path.startswith("//"):
				post_host = path[2:].split("/", 1)[0]
				path = "/" + path[2:].split("/", 1)[1]
			else:
				post_host = "html.duckduckgo.com"
			path = path.replace(" ", "%20")
			referer = "https://html.duckduckgo.com/html/?" + params
			h2, html = fetch(post_host, path, method="POST", post=post, referer=referer, cookie=cookie_header)
			if "result__a" in html:
				break
			for line in h2.split(crlf):
				low = line.lower().strip()
				if low.startswith("set-cookie:"):
					part = line.split(";", 1)[0]
					idx = part.lower().find("set-cookie:")
					part = part[idx + len("set-cookie:"):].strip()
					if part and part not in cookies:
						cookies.append(part)
			cookie_header = "; ".join(cookies)
			time.sleep(1.0)
			continue
		m = _re.search("url=([^" + Q + "]+)", html)
		if m:
			params = m.group(1)
		time.sleep(1.0)

	out = []
	blocks = _re.findall("<a[^>]*class=" + Q + "result__a" + Q + "[^>]*href=" + Q + "([^" + Q + "]+)" + Q + "[^>]*>(.*?)</a>", html)
	for pair in blocks[:max_results]:
		href, title = pair
		m = _re.search("uddg=([^&]*)", href)
		real = urllib.parse.unquote(m.group(1)) if m else href
		if real.startswith("//"):
			real = "https:" + real
		clean_title = _re.sub("<[^>]+>", "", title).strip()
		if clean_title and real:
			out.append({"title": clean_title, "url": real, "snippet": ""})
	snips = _re.findall("<a[^>]*class=" + Q + "result__snippet" + Q + "[^>]*>(.*?)</a>", html)
	for i, hit in enumerate(out):
		if i < len(snips):
			hit["snippet"] = " ".join(_re.sub("<[^>]+>", "", snips[i]).split())
	return out
def _format_tor_results(query, results):
	if not results:
		return f"no tor search results for: {query}"
	lines = [f"tor search results for: {query}"]
	for i, r in enumerate(results, 1):
		lines.append(f"{i}. {r[chr(116)+chr(105)+chr(116)+chr(108)+chr(101)]} — {r[chr(117)+chr(114)+chr(108)]}")
		if r.get("snippet"):
			lines.append(f" {r[chr(115)+chr(110)+chr(105)+chr(112)+chr(112)+chr(101)+chr(116)]}")
	return "\n".join(lines)[:1800]

def t_lookup(arg):
    q, err = _check_query_safety(arg)
    if err:
        return err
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

        lines = []
        for i, d in enumerate(docs[:4], 1):
            title = d.get("title") or "Untitled"
            authors = ", ".join((d.get("author_name") or ["Unknown"])[:2])
            year = d.get("first_publish_year") or "?"
            isbn = (d.get("isbn") or ["n/a"])[0]
            lines.append(f"{i}. {title} — {authors} ({year}) [ISBN: {isbn}]")
        return "\n".join(lines)[:1500]
    except Exception as e:
        return f"error: {e}"


def t_web(arg):
    """web <query>, web search <query>, web search fr <query>, web search en <query>.
    
    Default: SearXNG via Tor (anonymous). 
    Risky queries (emails, phones, SSN, addresses): Brave clearnet.
    Explicit en/fr: Brave clearnet.
    """
    q, err = _check_query_safety(arg)
    if err:
        return err
    try:
        parts = q.split()
        if parts[0].lower() == "wiki" and len(parts) >= 2:
            lang = parts[1].lower() if len(parts) >= 3 and parts[1].lower() in ("fr", "en") else "en"
            topic = " ".join(parts[2:] if len(parts) >= 3 and parts[1].lower() in ("fr", "en") else parts[1:])
            url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic.replace(' ', '_'))}"
            data = _http_get_json(url)
            title = data.get("title") or topic
            extract = (data.get("extract") or "").strip()
            if not extract:
                return f"no wiki summary for: {topic}"
            return f"{title} ({lang}): {extract}"[:1500]

        lang = None
        search_q = q
        if parts[0].lower() == "search" and len(parts) >= 2:
            lang = parts[1].lower() if len(parts) >= 3 and parts[1].lower() in ("fr", "en", "tor") else None
        if lang:
            search_q = " ".join(parts[2:])
        else:
            search_q = q

        if lang in ("en", "fr"):
            # explicit lang -> Brave clearnet
            hits = _brave_search(search_q, lang=lang, max_results=3)
            return _format_search_results(search_q, hits) + " (brave, non-anon, limited)"

        # auto-classify risk
        risk = _classify_risk(search_q)
        if risk == "clearnet":
            # personal identifiers -> Brave clearnet (no Tor correlation)
            hits = _brave_search(search_q, lang=None, max_results=5)
            return _format_search_results(search_q, hits) + " (brave, non-anon, personal identifiers detected)"

        # default: SearXNG via Tor
        try:
            hits = _searxng_search(search_q, max_results=5)
            if hits:
                return _format_tor_results(search_q, hits)
        except Exception:
            hits = _ddg_search_tor(search_q, max_results=5)
            return _format_tor_results(search_q, hits) + " (searxng failed, ddg fallback)"
    except Exception as e:
        return f"error: {e}"


def _resolve_book_file(raw_path):
    expanded = _x((raw_path or "").strip().strip('"').strip("'"))
    books_root = os.path.realpath(os.path.expanduser("~/Documents/books"))
    if not os.path.isabs(expanded) and not expanded.startswith(("~", "/")):
        candidate = os.path.realpath(os.path.join(books_root, expanded))
    else:
        candidate = os.path.realpath(expanded)

    if not os.path.isfile(candidate):
        return None, f"error: file not found: {candidate}"
    if os.path.commonpath([books_root, candidate]) != books_root:
        return None, "error: path must stay inside ~/Documents/books"
    return candidate, None


def parse_book_filename(path_or_name):
    stem = os.path.splitext(os.path.basename(path_or_name))[0]
    isbn_match = re.search(r"\b(97[89]\d{10}|\d{9}[\dXx])\b", stem)
    isbn = isbn_match.group(1) if isbn_match else None

    raw_parts = [p.strip() for p in re.split(r"\s+--\s+|\s+-\s+", stem) if p.strip()]
    year = None
    cleaned_parts = []

    noise_exact = {"anna’s archive", "anna's archive", "annas archive"}
    for part in raw_parts:
        low = part.lower()
        if low in noise_exact:
            continue
        if re.fullmatch(r"[0-9a-fA-F]{32,64}", part):
            continue
        if re.fullmatch(r"(14[5-9]\d|1[5-9]\d\d|20\d\d)", part):
            year = int(part)
            continue
        if isbn and part == isbn:
            continue
        cleaned_parts.append(part)

    title = cleaned_parts[0] if len(cleaned_parts) >= 1 else stem
    author = cleaned_parts[1] if len(cleaned_parts) >= 2 else None

    return {
        "filename": os.path.basename(path_or_name),
        "title": title,
        "author": author,
        "year": year,
        "isbn": isbn,
    }


def t_match_book(arg):
    path, err = _resolve_book_file(arg)
    if err:
        return err

    meta = parse_book_filename(path)
    try:
        docs = []
        matched_by = None

        if meta["isbn"]:
            q_safe, q_err = _check_query_safety(meta["isbn"])
            if q_err:
                return q_err
            url = f"https://openlibrary.org/search.json?isbn={urllib.parse.quote(q_safe)}&limit=3"
            data = _http_get_json(url)
            docs = data.get("docs") or []
            if docs:
                matched_by = f"isbn:{meta['isbn']}"

        if not docs:
            query_bits = [b for b in (meta["title"], meta["author"]) if b]
            q_safe, q_err = _check_query_safety(" ".join(query_bits))
            if q_err:
                return q_err
            url = f"https://openlibrary.org/search.json?q={urllib.parse.quote(q_safe)}&limit=3"
            data = _http_get_json(url)
            docs = data.get("docs") or []
            if docs:
                matched_by = "title+author"

        if not docs:
            return (
                f"file: {meta['filename']}\n"
                f"parsed: title={meta['title']!r}, author={meta['author']!r}, "
                f"year={meta['year']}, isbn={meta['isbn']}\n"
                f"openlibrary: no match found"
            )

        top = docs[0]
        ol_title = top.get("title") or "Unknown"
        ol_authors = ", ".join((top.get("author_name") or ["Unknown"])[:2])
        ol_year = top.get("first_publish_year") or "?"
        ol_key = top.get("key") or ""
        ol_isbn = (top.get("isbn") or [meta["isbn"] or "n/a"])[0]

        year_note = ""
        if meta["year"] and isinstance(ol_year, int):
            diff = abs(meta["year"] - ol_year)
            year_note = "exact year" if diff == 0 else f"year diff: {diff}y"

        status_bits = [f"via {matched_by}"]
        if year_note:
            status_bits.append(year_note)

        return (
            f"file: {meta['filename']}\n"
            f"match ({', '.join(status_bits)}): {ol_title} — {ol_authors} ({ol_year})\n"
            f"isbn: {ol_isbn} | key: {ol_key}"
        )[:1500]
    except Exception as e:
        return f"error: {e}"


DOWNLOADS_DIR = os.path.expanduser("~/.gintools/data/downloads")
MAX_FETCH_BYTES = 25 * 1024 * 1024


def _validate_fetch_url(raw_url):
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
    if (
        host in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::ffff:127.0.0.1")
        or host.endswith((".local", ".localhost", ".internal"))
        or host.startswith(("10.", "192.168.", "169.254.", "127."))
        or re.match(r"^172\.(1[6-9]|2\d|3[0-1])\.", host)
        or re.match(r"^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.", host)
    ):
        return None, f"error: blocked local/private host ({host})"
    return cleaned, None

def _detect_doc_kind(url_path, content_type):
    low_path = (url_path or "").lower()
    low_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if low_path.endswith(".pdf") or low_ct == "application/pdf":
        return "pdf"
    if low_path.endswith(".epub") or low_ct == "application/epub+zip":
        return "epub"
    if low_path.endswith((".html", ".htm")) or low_ct == "text/html":
        return "html"
    if low_path.endswith((".txt", ".md", ".json", ".csv", ".log", ".toml", ".yaml", ".yml", ".py", ".sh")) or low_ct.startswith("text/"):
        return "text"
    if low_path.endswith(".zip") or low_ct == "application/zip":
        return "zip"
    return "bin"


def _resolve_fetch_dest(raw_dest, url_path, kind):
    default_name = os.path.basename(urllib.parse.unquote(url_path or ""))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", default_name or "download").strip("._") or "download"
    if kind in ("pdf", "epub") and not stem.lower().endswith(f".{kind}"):
        default_name = f"{stem}.{kind}"
    else:
        default_name = stem

    if raw_dest:
        dest = _x(raw_dest)
        if os.path.isdir(dest) or raw_dest.endswith(("/", "\\")):
            dest = os.path.join(dest, default_name)
    else:
        dest = os.path.join(DOWNLOADS_DIR, default_name)
    return dest


def t_img(arg):
    q, err = _check_query_safety(arg)
    if err:
        return err
    try:
        _consume_web_budget()
        token_url = "https://duckduckgo.com/?q=" + urllib.parse.quote(q) + "&iax=images&ia=images"
        req = urllib.request.Request(
            token_url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        vqd = ""
        for pat in (r"vqd=[\x27\"]?([^&\x27\"]+)", r"vqd=([0-9-]+)"):
            m = re.search(pat, html)
            if m:
                vqd = m.group(1)
                break
        if not vqd:
            return f"error: could not obtain image search token for: {q}"

        img_api = (
            "https://duckduckgo.com/i.js?l=wt-wt&o=json&q="
            + urllib.parse.quote(q)
            + "&vqd="
            + urllib.parse.quote(vqd)
            + "&f=,,,,,&p=1"
        )
        data = _http_get_json(img_api)
        results = data.get("results") or []
        if not results:
            return f"no image results for: {q}"

        out_dir = Path("/tmp/gin_images")
        out_dir.mkdir(parents=True, exist_ok=True)
        allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
        candidates = []

        for idx, item in enumerate(results[:8], 1):
            if not isinstance(item, dict):
                continue
            cand_url = (item.get("image") or item.get("thumbnail") or "").strip()
            valid_url, u_err = _validate_fetch_url(cand_url)
            if u_err or not valid_url:
                continue
            parsed = urllib.parse.urlparse(valid_url)
            ext = os.path.splitext(parsed.path)[1].lower()
            if ext not in allowed_exts:
                ext = ".jpg"
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", q.lower()).strip("_")[:24] or "img"
            dest = out_dir / f"{stem}_{idx}{ext}"
            try:
                dl_req = urllib.request.Request(
                    valid_url,
                    headers={"User-Agent": "gintools/1.0"},
                )
                with urllib.request.urlopen(dl_req, timeout=15) as dl_resp:
                    blob = dl_resp.read(8 * 1024 * 1024 + 1)
                if len(blob) < 256 or len(blob) > 8 * 1024 * 1024:
                    continue
                dest.write_bytes(blob)
                candidates.append(f"{idx}. {dest} ({len(blob)}B) <- {valid_url}")
                if len(candidates) >= 3:
                    break
            except Exception:
                continue

        if not candidates:
            urls = [
                (r.get("image") or r.get("thumbnail") or "").strip()
                for r in results[:5]
                if isinstance(r, dict) and (r.get("image") or r.get("thumbnail"))
            ]
            if not urls:
                return f"no downloadable images for: {q}"
            return "Image URLs found (download skipped):\n" + "\n".join(f"- {u}" for u in urls)

        first_path = candidates[0].split()[1]
        joined = "\n".join(candidates)
        return (
            f"Saved images:\n{joined}\nInspect top image with: [tool] see {first_path} Describe this image."
        )[:1800]
    except Exception as e:
        return f"error: {e}"


def t_fetch(arg):
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: fetch <url> [dest_path]"
    parts = raw.split(None, 1)
    url, err = _validate_fetch_url(parts[0])
    if err:
        return err
    raw_dest = parts[1].strip() if len(parts) > 1 else ""

    try:
        _consume_web_budget()
        parsed = urllib.parse.urlparse(url)
        class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                _, r_err = _validate_fetch_url(newurl)
                if r_err:
                    raise urllib.error.URLError(r_err)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        opener = urllib.request.build_opener(_SafeRedirectHandler())
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "gintools/1.0 (local-cli-agent)"},
        )
        with opener.open(req, timeout=15) as resp:
            ctype = resp.headers.get("Content-Type", "")
            kind = _detect_doc_kind(parsed.path, ctype)


            dest = _resolve_fetch_dest(raw_dest, parsed.path, kind)
            parent = os.path.dirname(dest)
            if parent:
                os.makedirs(parent, exist_ok=True)

            total_bytes = 0
            fd, tmp_path = tempfile.mkstemp(prefix=".fetch_", dir=parent or ".")
            try:
                with os.fdopen(fd, "wb") as out_f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_FETCH_BYTES:
                            raise RuntimeError(f"file exceeds max size ({MAX_FETCH_BYTES // (1024 * 1024)} MB)")
                        out_f.write(chunk)
                os.replace(tmp_path, dest)
                tmp_path = None
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

        preview = ""
        if kind in ("text", "html"):
            try:
                with open(dest, encoding="utf-8", errors="replace") as f:
                    raw_txt = f.read(2000)
                if kind == "html":
                    raw_txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_txt, flags=re.IGNORECASE | re.DOTALL)
                    raw_txt = re.sub(r"<[^>]+>", " ", raw_txt)
                    raw_txt = " ".join(raw_txt.split())
                if raw_txt.strip():
                    preview = f"\n---\n{raw_txt.strip()[:1200]}"
            except OSError:
                pass
        return f"fetched {kind.upper()} -> {dest} ({total_bytes} bytes){preview}"
    except Exception as e:
        return f"error: {e}"
