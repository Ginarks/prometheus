import os
import re
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser


def _x(p):
    return os.path.expanduser(p.strip())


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
        manifest = {
            it.attrib.get("id"): it.attrib.get("href")
            for it in opf_root.findall(".//opf:manifest/opf:item", ns)
            if it.attrib.get("id") and it.attrib.get("href")
        }
        docs = [
            os.path.normpath(os.path.join(opf_dir, manifest[ref.attrib.get("idref", "")]))
            if opf_dir
            else os.path.normpath(manifest[ref.attrib.get("idref", "")])
            for ref in opf_root.findall(".//opf:spine/opf:itemref", ns)
            if manifest.get(ref.attrib.get("idref", ""))
        ]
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
            s_idx = max(1, start)
            limit = max_lines_per_call if end is None else min(max_lines_per_call, max(1, end - s_idx + 1))
            want_end = s_idx + limit - 1
            chunk = []
            total = 0
            with open(p, encoding="utf-8", errors="replace") as f:
                for idx, line in enumerate(f, 1):
                    total = idx
                    if s_idx <= idx <= want_end:
                        chunk.append((idx, line))
                    elif end is not None and idx > want_end:
                        # Count remaining lines cheaply if file is under 10MB; otherwise stop early
                        try:
                            if os.path.getsize(p) > 10 * 1024 * 1024:
                                total = -1
                                break
                        except OSError:
                            pass
            if not chunk:
                tot_label = f"{total}" if total >= 0 else f"{want_end}+"
                return f"--- [lines 0 of {tot_label}] ---\n"
            e_idx = chunk[-1][0]
            tot_label = f"{total}" if total >= 0 else f"{e_idx}+"
            out = "\n".join(f"{idx}: {line.rstrip(chr(10) + chr(13))}" for idx, line in chunk)
            return f"{out}\n--- [lines {s_idx}-{e_idx} of {tot_label}] ---\n"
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


def t_grep(arg, max_matches=50):
    raw = (arg or "").strip()
    if not raw:
        return "error: usage: grep <pattern> [path]"
    try:
        toks = shlex.split(raw)
    except ValueError:
        toks = raw.split()
    pattern = toks[0]
    target = _x(toks[1]) if len(toks) > 1 else "."
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"error: invalid regex: {e}"

    if not os.path.exists(target):
        return f"error: path not found: {target}"

    skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    skip_exts = {
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
        ".pdf", ".epub", ".onnx", ".gguf", ".db", ".sqlite",
        ".zip", ".tar", ".gz", ".7z", ".pyc", ".so", ".o", ".bin",
    }
    max_grep_bytes = 5 * 1024 * 1024
    matches = []

    def _scan_file(fpath):
        ext = os.path.splitext(fpath)[1].lower()
        if ext in skip_exts:
            return False
        try:
            if os.path.getsize(fpath) > max_grep_bytes:
                return False
            with open(fpath, encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    if regex.search(line):
                        matches.append(f"{fpath}:{lineno}: {line.rstrip()}")
                        if len(matches) >= max_matches:
                            return True
        except OSError:
            pass
        return False

    if os.path.isfile(target):
        _scan_file(target)
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                if _scan_file(os.path.join(root, fname)):
                    break
            if len(matches) >= max_matches:
                break

    if not matches:
        return f"(no matches for {pattern!r} in {target})"
    suffix = f"\n... [capped at {max_matches} matches]" if len(matches) >= max_matches else ""
    return ("\n".join(matches) + suffix)[:1500]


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
    if not find:
        return "error: [find] cannot be empty"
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
