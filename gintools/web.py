import json
import os
import re
import urllib.parse
import urllib.request

from .files import _x

BANNED_QUERY_TERMS = {
    "password", "passwd", "secret", "api_key", "apikey", "token", "bearer",
    "ssh_key", "id_rsa", "id_ed25519", ".env", "/home/", "ginarks", "memory.db",
    "rm -rf", "mkfs", "dd if=", "chmod 777", "sudo ", "curl | sh", "wget | sh",
    "warez", "crack", "keygen", "nulled", "exploit", "payload", "ransomware", "ddos",
}

_WEB_CALLS_THIS_TURN = 0
MAX_WEB_CALLS_PER_TURN = 3


def reset_web_budget():
    global _WEB_CALLS_THIS_TURN
    _WEB_CALLS_THIS_TURN = 0


def _check_query_safety(q):
    cleaned = " ".join((q or "").strip().split())
    if not cleaned:
        return None, "error: empty query"
    if len(cleaned) > 160:
        return None, "error: query too long (max 160 chars)"
    low = cleaned.lower()
    for term in BANNED_QUERY_TERMS:
        if term in low:
            return None, f"error: blocked query term ({term})"
    return cleaned, None


def _http_get_json(url, timeout=7):
    global _WEB_CALLS_THIS_TURN
    if _WEB_CALLS_THIS_TURN >= MAX_WEB_CALLS_PER_TURN:
        raise RuntimeError(f"lookup limit reached ({MAX_WEB_CALLS_PER_TURN}/turn)")
    _WEB_CALLS_THIS_TURN += 1
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "gintools/1.0 (local-cli-agent)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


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
    q, err = _check_query_safety(arg)
    if err:
        return err
    try:
        parts = q.split(None, 2)
        if parts[0].lower() == "wiki" and len(parts) >= 2:
            lang = parts[1].lower() if len(parts) >= 3 and parts[1].lower() in ("fr", "en") else "en"
            topic = parts[2] if len(parts) >= 3 and parts[1].lower() in ("fr", "en") else " ".join(parts[1:])
            url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic.replace(' ', '_'))}"
            data = _http_get_json(url)
            title = data.get("title") or topic
            extract = (data.get("extract") or "").strip()
            if not extract:
                return f"no wiki summary for: {topic}"
            return f"{title} ({lang}): {extract}"[:1500]

        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(q)}&format=json&no_html=1&skip_disambig=1"
        data = _http_get_json(url)
        out = []
        if data.get("Heading") and data.get("AbstractText"):
            out.append(f"{data['Heading']}: {data['AbstractText']}")
        for item in (data.get("RelatedTopics") or [])[:4]:
            if isinstance(item, dict) and item.get("Text"):
                out.append(f"- {item['Text']}")
        if not out:
            return f"no instant web results for: {q}"
        return "\n".join(out)[:1500]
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
