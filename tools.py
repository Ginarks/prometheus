#!/usr/bin/env python3
# Tool handlers for the Gin agent.
# loop.py owns the chat loop; this file owns what the agent may DO + the y/N gate.
# Add a tool = one branch in dispatch() + one line in the SYSTEM prompt.

import getpass
import hashlib
import os
import re
import sqlite3
import json
import subprocess
import urllib.parse
import urllib.request

ALLOW = os.path.expanduser("~/.gintools/allow.txt")
DB_PATH = os.path.expanduser("~/.gintools/memory.db")


def _x(p):
    return os.path.expanduser(p.strip())


def _allowed(cmd):
    try:
        with open(ALLOW) as f:
            rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except OSError:
        return False
    return any(cmd == r or cmd.startswith(r + " ") for r in rules)


def _open_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL DEFAULT 'fact',
            scope TEXT NOT NULL DEFAULT 'global',
            key_text TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            kind,
            scope,
            key_text,
            content,
            content='memories',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, kind, scope, key_text, content)
            VALUES (new.id, new.kind, new.scope, new.key_text, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, kind, scope, key_text, content)
            VALUES ('delete', old.id, old.kind, old.scope, old.key_text, old.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, kind, scope, key_text, content)
            VALUES ('delete', old.id, old.kind, old.scope, old.key_text, old.content);
            INSERT INTO memories_fts(rowid, kind, scope, key_text, content)
            VALUES (new.id, new.kind, new.scope, new.key_text, new.content);
        END;
        """
    )
    return conn


def t_remember(arg):
    # Expected syntax: <kind> | <key> | <content>  (or just <content>)
    parts = [p.strip() for p in arg.split("|")]
    if len(parts) >= 3:
        kind = parts[0] or "fact"
        key_text = parts[1]
        content = " ".join(" | ".join(parts[2:]).split())
    elif len(parts) == 2:
        kind = "fact"
        key_text = parts[0]
        content = " ".join(parts[1].split())
    else:
        kind = "fact"
        key_text = ""
        content = " ".join(arg.strip().split())

    if not content:
        return "error: missing memory content"

    scope = "project" if kind in ("plan", "file_map", "decision") else "global"
    h = hashlib.sha256(f"{kind}|{scope}|{content}".encode("utf-8")).hexdigest()

    conn = None
    try:
        conn = _open_db()
        cur = conn.execute(
            """
            INSERT INTO memories (kind, scope, key_text, content, content_hash, updated_at)
            VALUES (?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(content_hash) DO UPDATE SET
                key_text = COALESCE(NULLIF(excluded.key_text, ''), memories.key_text),
                updated_at = datetime('now')
            """,
            (kind, scope, key_text, content, h),
        )
        conn.commit()
        status = "stored" if cur.rowcount > 0 else "updated"
        return f"remembered [{kind}/{scope}] {content} ({status})"
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def t_recall(arg, limit=8):
    terms = re.findall(r"[A-Za-z0-9_./-]+", arg)
    if not terms:
        return "error: missing search terms"
    fts_query = " OR ".join(f'"{t}"' for t in terms[:8])

    conn = None
    try:
        conn = _open_db()
        rows = conn.execute(
            """
            SELECT m.kind, m.scope, m.key_text, m.content
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts), m.id DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        if not rows:
            return f"(no memory matches for: {' '.join(terms[:8])})"
        out_lines = [
            f"- [{kind}/{scope}]{f' ({key_text})' if key_text else ''}: {content}"
            for kind, scope, key_text, content in rows
        ]
        return "\n".join(out_lines)
    except Exception as e:
        return f"error: {e}"
    finally:
        if conn is not None:
            conn.close()


def t_run_sudo(cmd, password):
    full = f"sudo -S {cmd}"
    r = subprocess.run(
        full,
        shell=True,
        capture_output=True,
        text=True,
        stdin=subprocess.PIPE,
        input=password + "\n",
    )
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        return f"sudo FAILED [exit {r.returncode}]: {out[:1500] or '(no output)'}"
    return out[:1500] or "(no output)"


def _run_gated(cmd):
    print(f"  $ {cmd}   (y/N, 's' = with sudo, 'a' = always allow)? ", end="", flush=True)
    try:
        ans = input().strip().lower()
    except EOFError:
        print("  (stdin EOF - no input available; denied. If this is unexpected, check the terminal is attached.)")
        return "denied"
    except KeyboardInterrupt:
        print("\n  (interrupted at gate - denied)")
        return "denied"
    if ans == "s":
        try:
            pw = getpass.getpass("  sudo password: ")
        except (EOFError, KeyboardInterrupt):
            print("\n  (sudo password interrupted - denied)")
            return "denied"
        if not pw:
            print("  (empty sudo password - denied)")
            return "denied"
        return t_run_sudo(cmd, pw)
    if ans == "a":
        try:
            with open(ALLOW, "a") as f:
                f.write(cmd + "\n")
        except OSError:
            pass
        return t_run(cmd)
    if ans.startswith("y"):
        return t_run(cmd)
    return "denied"


from html.parser import HTMLParser
import shutil
import xml.etree.ElementTree as ET
import zipfile


class _EpubTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._buf = []

    def handle_data(self, data):
        cleaned = " ".join(data.split())
        if cleaned:
            self._buf.append(cleaned)

    def handle_endtag(self, tag):
        if tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._buf.append("\n")

    def text(self):
        out = " ".join(self._buf)
        out = re.sub(r" *\n *", "\n", out)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()


def _read_pdf_lines(path):
    bin_path = shutil.which("pdftotext") or "/usr/bin/pdftotext"
    r = subprocess.run([bin_path, "-layout", path, "-"], capture_output=True, text=True, errors="replace", timeout=30)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "pdftotext failed").strip())
    return r.stdout.splitlines(keepends=True)


def _read_epub_lines(path):
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "opf": "http://www.idpf.org/2007/opf"}
    lines = []
    with zipfile.ZipFile(path, "r") as zf:
        c_root = ET.fromstring(zf.read("META-INF/container.xml"))
        rf = c_root.find(".//c:rootfile", ns)
        if rf is None or not rf.attrib.get("full-path"):
            raise RuntimeError("missing OPF path in META-INF/container.xml")
        opf_path = rf.attrib["full-path"]
        opf_dir = os.path.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))
        manifest = {it.attrib.get("id"): it.attrib.get("href") for it in opf_root.findall(".//opf:manifest/opf:item", ns) if it.attrib.get("id") and it.attrib.get("href")}
        docs = [os.path.normpath(os.path.join(opf_dir, manifest[ref.attrib.get("idref", "")])) if opf_dir else os.path.normpath(manifest[ref.attrib.get("idref", "")]) for ref in opf_root.findall(".//opf:spine/opf:itemref", ns) if manifest.get(ref.attrib.get("idref", ""))]
        if not docs:
            docs = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for name in docs:
            try:
                html_str = zf.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            parser = _EpubTextParser()
            parser.feed(html_str)
            body = parser.text()
            if body:
                lines.append(f"=== {name} ===\n")
                lines.extend(body.splitlines(keepends=True))
                lines.append("\n")
    return lines


import shlex
from html.parser import HTMLParser
import shutil
import xml.etree.ElementTree as ET
import zipfile


class _EpubTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._buf = []

    def handle_data(self, data):
        cleaned = " ".join(data.split())
        if cleaned:
            self._buf.append(cleaned)

    def handle_endtag(self, tag):
        if tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._buf.append("\n")

    def text(self):
        out = " ".join(self._buf)
        out = re.sub(r" *\n *", "\n", out)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()


def _read_pdf_lines(path):
    bin_path = shutil.which("pdftotext") or "/usr/bin/pdftotext"
    r = subprocess.run([bin_path, "-layout", path, "-"], capture_output=True, text=True, errors="replace", timeout=30)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "pdftotext failed").strip())
    return r.stdout.splitlines(keepends=True)


def _read_epub_lines(path):
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "opf": "http://www.idpf.org/2007/opf"}
    lines = []
    with zipfile.ZipFile(path, "r") as zf:
        c_root = ET.fromstring(zf.read("META-INF/container.xml"))
        rf = c_root.find(".//c:rootfile", ns)
        if rf is None or not rf.attrib.get("full-path"):
            raise RuntimeError("missing OPF path in META-INF/container.xml")
        opf_path = rf.attrib["full-path"]
        opf_dir = os.path.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))
        manifest = {it.attrib.get("id"): it.attrib.get("href") for it in opf_root.findall(".//opf:manifest/opf:item", ns) if it.attrib.get("id") and it.attrib.get("href")}
        docs = [os.path.normpath(os.path.join(opf_dir, manifest[ref.attrib.get("idref", "")])) if opf_dir else os.path.normpath(manifest[ref.attrib.get("idref", "")]) for ref in opf_root.findall(".//opf:spine/opf:itemref", ns) if manifest.get(ref.attrib.get("idref", ""))]
        if not docs:
            docs = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for name in docs:
            try:
                html_str = zf.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            parser = _EpubTextParser()
            parser.feed(html_str)
            body = parser.text()
            if body:
                lines.append(f"=== {name} ===\n")
                lines.extend(body.splitlines(keepends=True))
                lines.append("\n")
    return lines


def _parse_read_arg(arg):
    raw = arg.strip()
    if not raw:
        return None, 1, None
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    end = None
    start = 1
    if len(toks) >= 2 and toks[-2].isdigit() and toks[-1].isdigit():
        start = int(toks[-2])
        end = int(toks[-1])
        toks = toks[:-2]
    elif len(toks) >= 1 and toks[-1].isdigit() and not os.path.exists(_x(raw)):
        start = int(toks[-1])
        toks = toks[:-1]
    path_str = " ".join(toks) if toks else raw
    if not os.path.exists(_x(path_str)) and os.path.exists(_x(raw)):
        path_str = raw
    return path_str, start, end


import shlex
from html.parser import HTMLParser
import shutil
import xml.etree.ElementTree as ET
import zipfile


class _EpubTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._buf = []

    def handle_data(self, data):
        cleaned = " ".join(data.split())
        if cleaned:
            self._buf.append(cleaned)

    def handle_endtag(self, tag):
        if tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._buf.append("\n")

    def text(self):
        out = " ".join(self._buf)
        out = re.sub(r" *\n *", "\n", out)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()


def _read_pdf_lines(path):
    bin_path = shutil.which("pdftotext") or "/usr/bin/pdftotext"
    r = subprocess.run([bin_path, "-layout", path, "-"], capture_output=True, text=True, errors="replace", timeout=30)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "pdftotext failed").strip())
    return r.stdout.splitlines(keepends=True)


def _read_epub_lines(path):
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "opf": "http://www.idpf.org/2007/opf"}
    lines = []
    with zipfile.ZipFile(path, "r") as zf:
        c_root = ET.fromstring(zf.read("META-INF/container.xml"))
        rf = c_root.find(".//c:rootfile", ns)
        if rf is None or not rf.attrib.get("full-path"):
            raise RuntimeError("missing OPF path in META-INF/container.xml")
        opf_path = rf.attrib["full-path"]
        opf_dir = os.path.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))
        manifest = {it.attrib.get("id"): it.attrib.get("href") for it in opf_root.findall(".//opf:manifest/opf:item", ns) if it.attrib.get("id") and it.attrib.get("href")}
        docs = [os.path.normpath(os.path.join(opf_dir, manifest[ref.attrib.get("idref", "")])) if opf_dir else os.path.normpath(manifest[ref.attrib.get("idref", "")]) for ref in opf_root.findall(".//opf:spine/opf:itemref", ns) if manifest.get(ref.attrib.get("idref", ""))]
        if not docs:
            docs = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for name in docs:
            try:
                html_str = zf.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            parser = _EpubTextParser()
            parser.feed(html_str)
            body = parser.text()
            if body:
                lines.append(f"=== {name} ===\n")
                lines.extend(body.splitlines(keepends=True))
                lines.append("\n")
    return lines


def _parse_read_arg(arg):
    raw = arg.strip()
    if not raw:
        return None, 1, None
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    end = None
    start = 1
    if len(toks) >= 2 and toks[-2].isdigit() and toks[-1].isdigit():
        start = int(toks[-2])
        end = int(toks[-1])
        toks = toks[:-2]
    elif len(toks) >= 1 and toks[-1].isdigit() and not os.path.exists(_x(raw)):
        start = int(toks[-1])
        toks = toks[:-1]
    path_str = " ".join(toks) if toks else raw
    if not os.path.exists(_x(path_str)) and os.path.exists(_x(raw)):
        path_str = raw
    return path_str, start, end


def t_read(arg, default_limit=150, max_lines_per_call=300):
    path_str, start, end = _parse_read_arg(arg)
    if not path_str:
        return "error: missing path"
    p = _x(path_str)
    lower = p.lower()
    try:
        if lower.endswith(".pdf"):
            lines = _read_pdf_lines(p)
        elif lower.endswith(".epub"):
            lines = _read_epub_lines(p)
        else:
            with open(p, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
    except Exception as e:
        return f"error: {e}"
    total = len(lines)
    s_idx = max(1, start)
    limit = max_lines_per_call if end is None else min(max_lines_per_call, max(1, end - s_idx + 1))
    e_idx = min(total, s_idx + limit - 1)
    if total == 0 or s_idx > total:
        return f"--- [lines 0 of {total}] ---\n"
    chunk = lines[s_idx - 1 : e_idx]
    out = "\n".join(f"{idx}: {line.rstrip(chr(10) + chr(13))}" for idx, line in enumerate(chunk, start=s_idx))
    return f"{out}\n--- [lines {s_idx}-{e_idx} of {total}] ---\n"

def t_append(path, body):
    path = _x(path)
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a") as f:
            f.write(("\n" + body) if body and not body.startswith("\n") else body)
        return f"appended {path} ({len(body)} chars)"
    except Exception as e:
        return f"error: {e}"


def t_edit(path, find, replace):
    path = _x(path)
    try:
        with open(path) as f:
            content = f.read()
    except Exception as e:
        return f"error: {e}"
    n = content.count(find)
    if n == 0:
        return "error: [find] not found - must match EXACTLY (spaces included)"
    if n > 1:
        return f"error: [find] matches {n} times - make it more specific"
    with open(path, "w") as f:
        f.write(content.replace(find, replace, 1))
    return f"edited {path} (1 exact match replaced)"


def t_ls(path="."):
    p = _x(path or ".")
    try:
        entries = sorted(os.listdir(p), key=lambda s: s.lower())
        out = []
        for name in entries:
            full = os.path.join(p, name)
            if os.path.isdir(full):
                out.append(f"{name}/")
            else:
                try:
                    size = os.path.getsize(full)
                    out.append(f"{name} ({size}B)")
                except OSError:
                    out.append(name)
        return "\n".join(out) if out else "(empty)"
    except Exception as e:
        return f"error: {e}"


def t_run(cmd):
    try:
        r = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )
        out = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            return f"exit {r.returncode}: {out[:1500] or '(no output)'}"
        return out[:1500] or "(no output)"
    except Exception as e:
        return f"error: {e}"


def t_write(path, content):
    p = _x(path)
    try:
        parent = os.path.dirname(p)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return f"wrote {p} ({len(content)} chars)"
    except Exception as e:
        return f"error: {e}"


def _collect_until_end(lines, start_idx):
    collected = []
    for line in lines[start_idx:]:
        if line.strip() == "END":
            break
        collected.append(line)
    return "\n".join(collected)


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
            lang = "fr" if len(parts) >= 3 and parts[1].lower() in ("fr", "en") else "en"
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


def dispatch(reply):
    lines = reply.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("[write] "):
            return t_write(l[8:].strip(), _collect_until_end(lines, i + 1))
        if l.startswith("[append] "):
            return t_append(l[9:].strip(), _collect_until_end(lines, i + 1))
        if l.startswith("[edit] "):
            path = l[7:].strip()
            find = rep = ""
            mode = None
            for x in lines[i + 1 :]:
                if x.strip() == "END":
                    break
                if x.startswith("[find]"):
                    mode = "find"
                    rest = x[6:][1:] if x[6:].startswith(" ") else x[6:]
                    if rest:
                        find = rest
                    continue
                if x.startswith("[replace]"):
                    mode = "replace"
                    rest = x[9:][1:] if x[9:].startswith(" ") else x[9:]
                    if rest:
                        rep = rest
                    continue
                if mode == "find":
                    find = (find + "\n" + x) if find else x
                elif mode == "replace":
                    rep = (rep + "\n" + x) if rep else x
            return t_edit(path, find, rep)

    for l in lines:
        if l.startswith("[tool] remember "):
            return t_remember(l[16:].strip())
        if l.startswith("[tool] recall "):
            return t_recall(l[14:].strip())
        if l.startswith("[tool] read "):
            return t_read(l[12:])
        if l.startswith("[tool] ls "):
            return t_ls(l[10:].strip())
        if l.startswith("[tool] lookup "):
            return t_lookup(l[14:].strip())
        if l.startswith("[tool] web "):
            return t_web(l[11:].strip())
        if l.startswith("[tool] match "):
            return t_match_book(l[13:].strip())
        if l.startswith("[tool] run "):
            cmd = l[11:].strip()
            if _allowed(cmd):
                print(f"  $ {cmd}   (auto-allowed)")
                return t_run(cmd)
            return _run_gated(cmd)
    return None
