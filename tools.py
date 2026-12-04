#!/usr/bin/env python3
# Tool handlers for the Gin agent.
# loop.py owns the chat loop; this file owns what the agent may DO + the y/N gate.
# Add a tool = one branch in dispatch() + one line in the SYSTEM prompt.

import getpass
import hashlib
import os
import re
import sqlite3
import subprocess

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
    if ans == "s":
        pw = getpass.getpass("  sudo password: ")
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


def t_read(arg, default_limit=150, max_lines_per_call=300):
    parts = arg.strip().split()
    if not parts:
        return "error: missing path"
    p = _x(parts[0])
    start = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
    end = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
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
        return f"error: {{e}}"

    total = len(lines)
    if total == 0:
        return "(empty file)"

    start = max(1, min(start, total))
    if end is None:
        end = min(total, start + default_limit - 1)
    else:
        end = max(start, min(total, end))

    if end - start + 1 > max_lines_per_call:
        end = start + max_lines_per_call - 1

    sliced = lines[start - 1 : end]
    numbered = "".join(f"{i}: {line}" for i, line in enumerate(sliced, start=start))
    if numbered and not numbered.endswith("\n"):
        numbered += "\n"
    footer = f"--- [lines {start}-{end} of {total}] ---"
    return numbered + footer


def t_ls(p):
    p = _x(p)
    r = subprocess.run(["ls", "-la", p], capture_output=True, text=True)
    return (r.stdout or r.stderr)[:1500]


def t_run(cmd, timeout=120):
    print(f"  [running: {cmd}]", flush=True)
    try:
        r = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"error: command timed out after {timeout}s"
    out = (r.stdout + r.stderr).strip()
    tag = f"  [exit {r.returncode}]" if r.returncode else ""
    return (out or "(no output)") + tag


def _collect_until_end(lines, start_idx):
    collected = []
    for x in lines[start_idx:]:
        if x.strip() == "END":
            break
        collected.append(x)
    return "\n".join(collected)


def t_write(path, body):
    path = _x(path)
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        return f"wrote {path} ({len(body)} chars)"
    except Exception as e:
        return f"error: {e}"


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
        if l.startswith("[tool] run "):
            cmd = l[11:].strip()
            if _allowed(cmd):
                print(f"  $ {cmd}   (auto-allowed)")
                return t_run(cmd)
            return _run_gated(cmd)
    return None
