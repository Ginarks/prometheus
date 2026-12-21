"""Semantic cross-file web checks and lightweight stdio LSP / CLI diagnostic bridge."""

from __future__ import annotations

from collections.abc import Iterable
import atexit
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any

from engine.fs_ops import resolve_cwd_path

_SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    "tmp",
}

_HTML_EXTS = {".html", ".htm"}
_JS_TS_EXTS = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"}

_HTML_ID_RE = re.compile(r"""\bid\s*=\s*["']([A-Za-z_][A-Za-z0-9_:-]*)["']""")
_HTML_SCRIPT_SRC_RE = re.compile(r"""<script\b[^>]*\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_IMPORTMAP_RE = re.compile(
    r"""<script\b[^>]*\btype\s*=\s*["']importmap["'][^>]*>(.*?)</script>""",
    re.IGNORECASE | re.DOTALL,
)
_JS_GET_BY_ID_RE = re.compile(r"""document\.getElementById\(\s*["']([A-Za-z_][A-Za-z0-9_:-]*)["']\s*\)""")
_JS_QUERY_ID_RE = re.compile(
    r"""(?:document|[A-Za-z_$][A-Za-z0-9_$]*)\.querySelector(?:All)?\(\s*["']#([A-Za-z_][A-Za-z0-9_:-]*)["']\s*\)"""
)
_JS_DYNAMIC_ID_RE = re.compile(
    r"""(?:\.id\s*=\s*["']([A-Za-z_][A-Za-z0-9_:-]*)["']|setAttribute\(\s*["']id["']\s*,\s*["']([A-Za-z_][A-Za-z0-9_:-]*)["']\s*\))"""
)
_JS_IMPORT_FROM_RE = re.compile(
    r"""^\s*import\s+(?:(?P<clause>[^;'\n]+?)\s+from\s+)?["'](?P<spec>[^"']+)["']""",
    re.MULTILINE,
)
_JS_DYNAMIC_IMPORT_RE = re.compile(r"""\bimport\(\s*["'](?P<spec>[^"']+)["']\s*\)""")

_JS_EXPORT_DECL_RE = re.compile(
    r"""^\s*export\s+(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)""",
    re.MULTILINE,
)
_JS_EXPORT_BRACE_RE = re.compile(r"""^\s*export\s*\{([^}]+)\}(?:\s*from\s*["']([^"']+)["'])?""", re.MULTILINE)
_JS_EXPORT_DEFAULT_RE = re.compile(r"""^\s*export\s+default\b""", re.MULTILINE)
_JS_EXPORT_STAR_RE = re.compile(r"""^\s*export\s+\*\s+from\s+["']([^"']+)["']""", re.MULTILINE)

_LSP_SERVER_DEFS: dict[str, tuple[tuple[str, list[str]], ...]] = {
    ".py": (
        ("basedpyright-langserver", ["basedpyright-langserver", "--stdio"]),
        ("pyright-langserver", ["pyright-langserver", "--stdio"]),
        ("pylsp", ["pylsp"]),
    ),
    ".js": (("typescript-language-server", ["typescript-language-server", "--stdio"]),),
    ".mjs": (("typescript-language-server", ["typescript-language-server", "--stdio"]),),
    ".jsx": (("typescript-language-server", ["typescript-language-server", "--stdio"]),),
    ".ts": (("typescript-language-server", ["typescript-language-server", "--stdio"]),),
    ".tsx": (("typescript-language-server", ["typescript-language-server", "--stdio"]),),
    ".go": (("gopls", ["gopls", "serve"]),),
    ".rs": (("rust-analyzer", ["rust-analyzer"]),),
}

_LANG_IDS = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascriptreact",
    ".ts": "typescript",
    ".tsx": "typescriptreact",
    ".go": "go",
    ".rs": "rust",
}


def _find_project_root(paths: Iterable[Path], cwd: str | None = None) -> Path:
    if cwd and str(cwd).strip():
        cand = Path(os.path.expanduser(str(cwd).strip()))
        if cand.is_dir():
            return cand.resolve()
    for p in paths:
        cur = p if p.is_dir() else p.parent
        for _ in range(5):
            if (cur / ".git").exists() or (cur / "index.html").is_file() or (cur / "package.json").is_file():
                return cur.resolve()
            if cur.parent == cur:
                break
            cur = cur.parent
    for p in paths:
        return (p if p.is_dir() else p.parent).resolve()
    return Path.cwd().resolve()


def _collect_project_web_files(root: Path, *, max_files: int = 120) -> tuple[list[Path], list[Path]]:
    html_files: list[Path] = []
    js_files: list[Path] = []
    for cur_root, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            fpath = Path(cur_root) / fname
            ext = fpath.suffix.lower()
            if ext in _HTML_EXTS:
                html_files.append(fpath)
            elif ext in _JS_TS_EXTS:
                js_files.append(fpath)
            if len(html_files) + len(js_files) >= max_files:
                return html_files, js_files
    return html_files, js_files


def _extract_js_exports(text: str) -> tuple[set[str], bool, list[str]]:
    """Return `(named_exports, has_default, reexport_specs)` parsed cleanly from JS/TS source."""
    named: set[str] = set()
    reexports: list[str] = []
    for m in _JS_EXPORT_DECL_RE.finditer(text):
        named.add(m.group(1))
    for m in _JS_EXPORT_BRACE_RE.finditer(text):
        body = m.group(1)
        for item in body.split(","):
            tok = item.strip()
            if not tok:
                continue
            if " as " in tok:
                _, alias = tok.rsplit(" as ", 1)
                tok = alias.strip()
            tok = re.sub(r"^type\s+", "", tok).strip()
            if tok == "default":
                named.add("default")
            elif tok:
                named.add(tok)
        if m.group(2):
            reexports.append(m.group(2).strip())
    for m in _JS_EXPORT_STAR_RE.finditer(text):
        reexports.append(m.group(1).strip())
    has_default = bool(_JS_EXPORT_DEFAULT_RE.search(text)) or ("default" in named)
    return named, has_default, reexports


def _resolve_relative_module(importer: Path, spec: str) -> Path | None:
    clean = spec.split("?", 1)[0].split("#", 1)[0].strip()
    if not clean:
        return None
    raw = (importer.parent / clean).resolve()
    candidates = [raw]
    if raw.suffix == "":
        for ext in (".js", ".mjs", ".ts", ".tsx", ".jsx"):
            candidates.append(Path(str(raw) + ext))
        for idx in ("index.js", "index.mjs", "index.ts", "index.tsx"):
            candidates.append(raw / idx)
    elif raw.suffix == ".js":
        # TS projects often import `./foo.js` cleanly for `./foo.ts`.
        candidates.extend([raw.with_suffix(".ts"), raw.with_suffix(".tsx"), raw.with_suffix(".mjs")])
    for c in candidates:
        if c.is_file():
            return c
    return None


def _parse_import_clause(clause: str | None) -> tuple[bool, list[str]]:
    """Return `(wants_default, [named_imports])` for an ES import clause."""
    if not clause:
        return False, []
    c = clause.strip()
    if not c or c.startswith("*"):
        return False, []
    wants_default = False
    named: list[str] = []
    if "{" in c:
        before, rest = c.split("{", 1)
        if before.strip().rstrip(","):
            wants_default = True
        inside = rest.split("}", 1)[0]
        for item in inside.split(","):
            tok = item.strip()
            if not tok or tok.startswith("type "):
                continue
            if " as " in tok:
                tok, _ = tok.split(" as ", 1)
            tok = tok.strip()
            if tok:
                named.append(tok)
    elif c:
        wants_default = True
    return wants_default, named


def check_web_crossfile_semantics(
    paths: Iterable[str | os.PathLike[str]],
    *,
    cwd: str | None = None,
) -> list[str]:
    """Check HTML<->JS DOM ID mismatches, missing <script>/relative ES imports, and export names."""
    resolved_inputs: list[Path] = []
    for p in paths:
        s = str(p or "").strip()
        if not s:
            continue
        cand = resolve_cwd_path(s, cwd)
        if cand.exists():
            resolved_inputs.append(cand.resolve())
    if not resolved_inputs:
        return []

    has_web_input = any(
        (p.is_dir() or p.suffix.lower() in (_HTML_EXTS | _JS_TS_EXTS))
        for p in resolved_inputs
    )
    if not has_web_input:
        return []

    root = _find_project_root(resolved_inputs, cwd=cwd)
    html_files, js_files = _collect_project_web_files(root)
    if not html_files and not js_files:
        return []

    issues: list[str] = []
    html_ids: set[str] = set()
    importmap_entries: dict[str, str] = {}

    for hpath in html_files:
        try:
            htxt = hpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        html_ids.update(_HTML_ID_RE.findall(htxt))
        rel_html = os.path.relpath(hpath, root)
        for m in _HTML_SCRIPT_SRC_RE.finditer(htxt):
            src = m.group(1).strip().split("?", 1)[0].split("#", 1)[0]
            if not src or src.startswith(("http://", "https://", "//", "data:")):
                continue
            target = (root / src.lstrip("/")).resolve() if src.startswith("/") else (hpath.parent / src).resolve()
            if not target.is_file():
                issues.append(f"{rel_html}: <script src=\"{src}\"> points to missing file `{os.path.relpath(target, root)}`")
        for m in _IMPORTMAP_RE.finditer(htxt):
            try:
                parsed = json.loads(m.group(1))
                imports = parsed.get("imports") if isinstance(parsed, dict) else None
                if isinstance(imports, dict):
                    for k, v in imports.items():
                        if isinstance(k, str) and isinstance(v, str):
                            importmap_entries[k] = v
            except ValueError:
                pass

    # Collect dynamically assigned element IDs across JS files to suppress false positives.
    dynamic_ids: set[str] = set()
    js_texts: dict[Path, str] = {}
    for jpath in js_files:
        try:
            txt = jpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        js_texts[jpath] = txt
        for m in _JS_DYNAMIC_ID_RE.finditer(txt):
            dyn = m.group(1) or m.group(2)
            if dyn:
                dynamic_ids.add(dyn)

    def _is_mapped_bare_import(spec: str) -> bool:
        if spec in importmap_entries:
            return True
        return any(k.endswith("/") and spec.startswith(k) for k in importmap_entries)

    export_cache: dict[Path, tuple[set[str], bool]] = {}

    def _resolve_exports_recursive(mod_path: Path, seen: set[Path] | None = None) -> tuple[set[str], bool]:
        if mod_path in export_cache:
            return export_cache[mod_path]
        visited = set(seen or ())
        if mod_path in visited:
            return set(), False
        visited.add(mod_path)
        txt = js_texts.get(mod_path)
        if txt is None:
            try:
                txt = mod_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return set(), False
        named, has_default, reexports = _extract_js_exports(txt)
        for spec in reexports:
            if spec.startswith("."):
                sub = _resolve_relative_module(mod_path, spec)
                if sub is not None:
                    sub_named, _ = _resolve_exports_recursive(sub, visited)
                    named.update(sub_named)
        export_cache[mod_path] = (named, has_default)
        return named, has_default

    known_dom_ids = html_ids | dynamic_ids
    for jpath, txt in js_texts.items():
        rel_js = os.path.relpath(jpath, root)
        if html_files:
            checked_ids: set[str] = set()
            for pat in (_JS_GET_BY_ID_RE, _JS_QUERY_ID_RE):
                for m in pat.finditer(txt):
                    dom_id = m.group(1)
                    if dom_id in checked_ids:
                        continue
                    checked_ids.add(dom_id)
                    if dom_id not in known_dom_ids:
                        avail = ", ".join(sorted(html_ids)[:6]) or "(none)"
                        issues.append(
                            f"{rel_js}: queries DOM id '#{dom_id}' missing from HTML (HTML ids: {avail})"
                        )

        seen_specs: set[tuple[str, str]] = set()
        for m in _JS_IMPORT_FROM_RE.finditer(txt):
            spec = m.group("spec").strip()
            clause = m.group("clause")
            key = (spec, str(clause or ""))
            if key in seen_specs:
                continue
            seen_specs.add(key)
            if spec.startswith(("http://", "https://", "data:", "node:")):
                continue
            if not spec.startswith("."):
                # Bare specifier: fine if declared in importmap (or package.json node_modules).
                if _is_mapped_bare_import(spec):
                    mapped = importmap_entries.get(spec, "")
                    if mapped.startswith("."):
                        m_target = (root / mapped).resolve()
                        if not m_target.exists():
                            issues.append(f"{rel_js}: importmap target `{mapped}` for '{spec}' is missing")
                continue
            target = _resolve_relative_module(jpath, spec)
            if target is None:
                issues.append(f"{rel_js}: broken relative import '{spec}' (target file not found)")
                continue
            wants_default, wanted_named = _parse_import_clause(clause)
            exported_named, has_default = _resolve_exports_recursive(target)
            rel_target = os.path.relpath(target, root)
            if wants_default and not has_default:
                issues.append(
                    f"{rel_js}: default import from '{spec}' ({rel_target}), which has no `export default`"
                )
            for sym in wanted_named:
                if sym not in exported_named:
                    avail_exports = ", ".join(sorted(exported_named)[:6]) or "(none)"
                    issues.append(
                        f"{rel_js}: imports '{sym}' from '{spec}' ({rel_target}), which exports [{avail_exports}]"
                    )

        for m in _JS_DYNAMIC_IMPORT_RE.finditer(txt):
            spec = m.group("spec").strip()
            if spec.startswith(".") and _resolve_relative_module(jpath, spec) is None:
                issues.append(f"{rel_js}: broken dynamic import('{spec}') (target file not found)")

    return issues


def encode_lsp_message(payload: dict[str, Any]) -> bytes:
    """Frame a JSON-RPC 2.0 LSP message with `Content-Length` headers."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def parse_lsp_frames(raw: bytes) -> list[dict[str, Any]]:
    """Decode zero or more complete `Content-Length` LSP JSON-RPC messages from bytes."""
    messages: list[dict[str, Any]] = []
    idx = 0
    total = len(raw)
    while idx < total:
        sep = raw.find(b"\r\n\r\n", idx)
        if sep == -1:
            break
        hdr_text = raw[idx:sep].decode("ascii", errors="replace")
        length = None
        for line in hdr_text.splitlines():
            if line.lower().startswith("content-length:"):
                try:
                    length = int(line.split(":", 1)[1].strip())
                except ValueError:
                    length = None
                break
        body_start = sep + 4
        if length is None or body_start + length > total:
            break
        body_bytes = raw[body_start : body_start + length]
        try:
            obj = json.loads(body_bytes.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                messages.append(obj)
        except ValueError:
            pass
        idx = body_start + length
    return messages


class LspError(RuntimeError):
    """Raised when a stdio LSP server fails to start, dies, or returns an error."""


class LspClient:
    """Thread-safe warm stdio JSON-RPC 2.0 LSP client keyed by workspace + language."""

    def __init__(
        self,
        workspace_root: str | os.PathLike[str],
        language: str,
        command: list[str],
        *,
        timeout: float = 15.0,
    ) -> None:
        self.workspace_root = str(Path(workspace_root).resolve())
        self.language = str(language or "").strip().lower() or "plaintext"
        self.command = [str(c) for c in command]
        self.timeout = float(timeout)
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()
        self._req_id = 0
        self._open: dict[str, int] = {}
        self._last_used = time.monotonic()
        self._writer: threading.Thread | None = None

    # -- process lifecycle -------------------------------------------------
    @property
    def key(self) -> tuple[str, str]:
        return (self.workspace_root, self.language)

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        """Public view of the underlying server process (test/diagnostic hook)."""
        return self._proc

    @property
    def last_used(self) -> float:
        return self._last_used

    @last_used.setter
    def last_used(self, value: float) -> None:
        self._last_used = float(value)

    def _pump_stderr(self, proc: subprocess.Popen[bytes] | None = None) -> None:
        target = proc or self._proc
        if target is None or target.stderr is None:
            return
        try:
            for _ in target.stderr:
                pass
        except (OSError, ValueError):
            pass

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def start(self) -> None:
        """Spawn the server (if needed) and complete the LSP handshake once."""
        with self._lock:
            self._last_used = time.monotonic()
            if self.is_alive():
                return
            merged_env = dict(os.environ)
            try:
                proc = subprocess.Popen(
                    self.command,
                    cwd=self.workspace_root or None,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=merged_env,
                )
            except OSError as exc:
                raise LspError(f"failed to spawn LSP server {self.command[0]!r}: {exc}") from exc
            self._proc = proc
            self._writer = threading.Thread(target=self._pump_stderr, args=(proc,), daemon=True)
            self._writer.start()
            self._req_id = 0
            self._open = {}
            try:
                resp = self._rpc(
                    "initialize",
                    {
                        "processId": os.getpid(),
                        "rootUri": Path(self.workspace_root).as_uri(),
                        "capabilities": {
                            "textDocument": {
                                "publishDiagnostics": {},
                                "synchronization": {"didSave": True},
                            },
                            "workspace": {"workspaceFolders": True},
                        },
                        "workspaceFolders": [
                            {"uri": Path(self.workspace_root).as_uri(), "name": Path(self.workspace_root).name}
                        ],
                    },
                )
            except LspError:
                self.close()
                raise
            if "error" in resp:
                self.close()
                raise LspError(f"LSP initialize failed for {self.command[0]!r}: {resp['error']}")
            self._notify("initialized", {})

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._open = {}
            if proc is None:
                return
            for frame in (
                {"jsonrpc": "2.0", "id": -1, "method": "shutdown", "params": None},
                {"jsonrpc": "2.0", "method": "exit", "params": None},
            ):
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(encode_lsp_message(frame))
                        proc.stdin.flush()
                except (OSError, ValueError):
                    break
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass

    # -- transport ---------------------------------------------------------
    def _write(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise LspError("LSP server is not running")
        try:
            proc.stdin.write(encode_lsp_message(payload))
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise LspError(f"LSP write failed: {exc}") from exc

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write(msg)

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise LspError("LSP server is not running")
        self._req_id += 1
        rid = self._req_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        self._write(payload)
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LspError(f"LSP request {method!r} timed out after {self.timeout:.1f}s")
            raw = _read_frame(proc.stdout, remaining, alive=lambda: proc.poll() is None)
            if raw is None:
                if proc.poll() is not None:
                    raise LspError(f"LSP server closed stdout during {method!r}")
                raise LspError(f"LSP request {method!r} timed out after {self.timeout:.1f}s")
            if raw.get("id") != rid:
                self._handle_unsolicited(raw)
                continue
            return raw

    def _handle_unsolicited(self, msg: dict[str, Any]) -> None:
        """Answer server-initiated requests so the server never stalls."""
        if msg.get("method") and any(k in msg for k in ("id",)) is not False:
            pass
        method = str(msg.get("method") or "")
        if "id" not in msg or not method:
            return
        try:
            if method == "workspace/configuration":
                items = (msg.get("params") or {}).get("items") or []
                self._write({"jsonrpc": "2.0", "id": msg["id"], "result": [{} for _ in items]})
            elif method == "workspace/workspaceFolders":
                self._write(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": [
                            {"uri": Path(self.workspace_root).as_uri(), "name": Path(self.workspace_root).name}
                        ],
                    }
                )
            elif method in ("client/registerCapability", "client/unregisterCapability", "window/workDoneProgress/create"):
                self._write({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            else:
                self._write({"jsonrpc": "2.0", "id": msg["id"], "result": None})
        except LspError:
            pass

    # -- document sync & queries -------------------------------------------
    def open_document(self, fpath: str | os.PathLike[str], text: str | None = None) -> str:
        """Send `textDocument/didOpen` once per URI and return the document URI."""
        path = Path(fpath).resolve()
        uri = path.as_uri()
        with self._lock:
            self.start()
            self._last_used = time.monotonic()
            if uri in self._open:
                return uri
            body = text
            if body is None:
                try:
                    body = path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    raise LspError(f"cannot read {path}: {exc}") from exc
            self._open[uri] = 1
            self._notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": _LANG_IDS.get(path.suffix.lower(), self.language),
                        "version": 1,
                        "text": body,
                    }
                },
            )
            return uri

    def sync_document(self, fpath: str | os.PathLike[str], text: str | None = None) -> tuple[str, int]:
        """Ensure document is open and push latest text via `didOpen` or incremented `didChange`."""
        path = Path(fpath).resolve()
        uri = path.as_uri()
        with self._lock:
            self.start()
            self._last_used = time.monotonic()
            if uri not in self._open:
                return self.open_document(path, text=text), 1
            body = text
            if body is None:
                try:
                    body = path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    raise LspError(f"cannot read {path}: {exc}") from exc
            next_ver = self._open[uri] + 1
            self._open[uri] = next_ver
            self._notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": next_ver},
                    "contentChanges": [{"text": body}],
                },
            )
            return uri, next_ver

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self.start()
            self._last_used = time.monotonic()
            return self._rpc(method, params)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.start()
            self._last_used = time.monotonic()
            self._notify(method, params)

    def document_symbols(self, fpath: str | os.PathLike[str]) -> list[dict[str, Any]]:
        """Query `textDocument/documentSymbol` for `fpath`."""
        uri = self.open_document(fpath)
        resp = self.request("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
        res = resp.get("result")
        return list(res) if isinstance(res, list) else []

    def references(
        self,
        fpath: str | os.PathLike[str],
        line: int,
        character: int,
        *,
        include_declaration: bool = True,
    ) -> list[dict[str, Any]]:
        """Query `textDocument/references` at zero-based `(line, character)`."""
        uri = self.open_document(fpath)
        resp = self.request(
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": {"line": int(line), "character": int(character)},
                "context": {"includeDeclaration": bool(include_declaration)},
            },
        )
        res = resp.get("result")
        return list(res) if isinstance(res, list) else []

    def diagnostics_for(self, fpath: str | os.PathLike[str], *, timeout_s: float = 4.0) -> list[str]:
        """Sync the file and collect `publishDiagnostics` entries until quiet or timeout."""
        path = Path(fpath).resolve()
        results: list[str] = []
        with self._lock:
            uri, _ = self.sync_document(path)
            deadline = time.monotonic() + float(timeout_s)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                proc = self._proc
                if proc is None or proc.stdout is None:
                    break
                raw = _read_frame(proc.stdout, min(remaining, 1.0))
                if raw is None:
                    break
                if raw.get("method") != "textDocument/publishDiagnostics":
                    self._handle_unsolicited(raw)
                    continue
                params = raw.get("params") or {}
                p_uri = str(params.get("uri") or "")
                if p_uri != uri:
                    continue
                results.extend(_format_diagnostics(params.get("diagnostics") or [], self.workspace_root, default_uri=p_uri))
                break
        return results


def _alive(fn: Any) -> bool:
    try:
        return bool(fn())
    except Exception:
        return True


def _read_frame(
    stream: Any, timeout_s: float, alive: Any = None
) -> dict[str, Any] | None:
    """Read one `Content-Length` framed message; `None` on EOF or timeout."""
    header = b""
    while not header.endswith(b"\r\n\r\n"):
        chunk = _read_chunk(stream, 1, timeout_s, alive=alive)
        if chunk is None:
            return None
        header += chunk
        if len(header) > 8192:
            return None
    length = None
    for line in header.decode("ascii", errors="replace").splitlines():
        if line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
            break
    if length is None or length < 0:
        return None
    body = b""
    while len(body) < length:
        chunk = _read_chunk(stream, length - len(body), timeout_s, alive=alive)
        if chunk is None:
            return None
        body += chunk
    try:
        obj = json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _read_chunk(
    stream: Any, size: int, timeout_s: float, alive: Any = None
) -> bytes | None:
    """Read up to `size` bytes honoring a deadline (relies on non-blocking-safe peek)."""
    import select

    deadline = time.monotonic() + max(timeout_s, 0.01)
    fd = stream.fileno()
    out = b""
    while len(out) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if alive is not None and not out and not _alive(alive):
            return None
        try:
            ready, _, _ = select.select([fd], [], [], remaining)
        except (OSError, ValueError):
            break
        if not ready:
            break
        try:
            chunk = os.read(fd, size - len(out))
        except OSError:
            return None if not out else out
        if not chunk:
            return None if not out else out
        out += chunk
    return out or None


def _format_diagnostics(
    diags: Iterable[dict[str, Any]],
    root: str | os.PathLike[str],
    *,
    default_uri: str = "",
) -> list[str]:
    out: list[str] = []
    base = str(root)
    default_file = default_uri[7:] if default_uri.startswith("file://") else default_uri
    for d in diags:
        severity = int(d.get("severity") or 1)
        if severity > 2:
            continue
        sev_label = "error" if severity == 1 else "warning"
        fname = str(d.get("file") or default_file or "")
        line_no = int((((d.get("range") or {}).get("start") or {}).get("line", 0))) + 1
        msg_txt = str(d.get("message") or "").splitlines()[0][:180] if d.get("message") else ""
        if not msg_txt:
            continue
        prefix = ""
        if fname:
            try:
                prefix = os.path.relpath(fname, base) + ":"
            except ValueError:
                prefix = fname + ":"
        out.append(f"{prefix}{line_no} [{sev_label}] {msg_txt}")
    return out


class LspClientPool:
    """Thread-safe cache of warm `LspClient` instances keyed by `(workspace_root, language)`."""

    def __init__(self, *, timeout: float = 15.0, idle_timeout_s: float = 300.0) -> None:
        self.timeout = float(timeout)
        self.idle_timeout_s = float(idle_timeout_s)
        self._lock = threading.Lock()
        self._clients: dict[tuple[str, str], LspClient] = {}

    def evict_idle(self, *, now: float | None = None) -> int:
        """Close and remove cached clients inactive longer than `idle_timeout_s`."""
        if self.idle_timeout_s <= 0:
            return 0
        cur = time.monotonic() if now is None else float(now)
        stale: list[LspClient] = []
        with self._lock:
            for key in list(self._clients):
                client = self._clients[key]
                if not client.is_alive() or (cur - client.last_used) >= self.idle_timeout_s:
                    stale.append(self._clients.pop(key))
        for client in stale:
            client.close()
        return len(stale)

    def get(self, workspace_root: str | os.PathLike[str], language: str) -> LspClient | None:
        """Return a started warm client for the key, or `None` when no server is installed."""
        self.evict_idle()
        root = str(Path(workspace_root).resolve())
        lang = str(language or "").strip().lower()
        key = (root, lang)
        with self._lock:
            existing = self._clients.get(key)
            if existing is not None and existing.is_alive():
                # Refresh idle tracking: a client being handed out is in active
                # use and must not be evicted by the next evict_idle() sweep.
                existing.last_used = time.monotonic()
                return existing
            if existing is not None:
                existing.close()
                self._clients.pop(key, None)
            cmd = _find_lsp_command_for_language(lang)
            if cmd is None:
                return None
            client = LspClient(root, lang, cmd, timeout=self.timeout)
            try:
                client.start()
            except LspError:
                client.close()
                return None
            client.last_used = time.monotonic()
            self._clients[key] = client
            return client

    def release(self, client: LspClient | None) -> None:
        """No-op hook: warm clients stay cached until `evict_idle` or `close_all`."""
        return None

    def keys(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._clients)

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()


_LSP_POOL = LspClientPool()


def shutdown_all_lsp_clients() -> None:
    """Close all warm background LSP servers managed by the global pool."""
    _LSP_POOL.close_all()


atexit.register(shutdown_all_lsp_clients)


def _find_lsp_command_for_language(language: str) -> list[str] | None:
    """Resolve a server command for a language id (or a file extension)."""
    lang = str(language or "").strip().lower()
    if not lang:
        return None
    if lang.startswith("."):
        return _find_lsp_command(lang)
    for ext, lang_id in _LANG_IDS.items():
        if lang_id == lang:
            cmd = _find_lsp_command(ext)
            if cmd:
                return cmd
    return None


def _find_lsp_command(ext: str) -> list[str] | None:
    for binary, argv in _LSP_SERVER_DEFS.get(ext, ()):
        resolved = shutil.which(binary)
        if resolved:
            return [resolved, *argv[1:]]
    return None


def _run_lsp_diagnostics_with_server(
    files: list[Path],
    root: Path,
    cmd: list[str],
    *,
    timeout_s: float = 4.0,
) -> list[str]:
    """Query an installed stdio LSP server via `initialize` + `didOpen` for diagnostics."""
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return []
    assert proc.stdin is not None and proc.stdout is not None

    req_id = 1
    root_uri = root.as_uri()
    try:
        proc.stdin.write(
            encode_lsp_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "initialize",
                    "params": {
                        "processId": os.getpid(),
                        "rootUri": root_uri,
                        "capabilities": {"textDocument": {"publishDiagnostics": {}}},
                    },
                }
            )
        )
        proc.stdin.write(encode_lsp_message({"jsonrpc": "2.0", "method": "initialized", "params": {}}))
        for fpath in files[:8]:
            lang = _LANG_IDS.get(fpath.suffix.lower(), "plaintext")
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            proc.stdin.write(
                encode_lsp_message(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didOpen",
                        "params": {
                            "textDocument": {
                                "uri": fpath.as_uri(),
                                "languageId": lang,
                                "version": 1,
                                "text": text,
                            }
                        },
                    }
                )
            )
        proc.stdin.write(encode_lsp_message({"jsonrpc": "2.0", "id": req_id + 1, "method": "shutdown", "params": None}))
        proc.stdin.write(encode_lsp_message({"jsonrpc": "2.0", "method": "exit", "params": None}))
        proc.stdin.close()
        out_bytes, _ = proc.communicate(timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            out_bytes, _ = proc.communicate(timeout=1.0)
        except Exception:
            out_bytes = b""

    diags: list[str] = []
    for msg in parse_lsp_frames(out_bytes):
        if msg.get("method") != "textDocument/publishDiagnostics":
            continue
        params = msg.get("params") or {}
        uri = str(params.get("uri") or "")
        fname = uri[7:] if uri.startswith("file://") else uri
        rel_name = os.path.relpath(fname, root) if fname and Path(fname).exists() else fname
        for d in params.get("diagnostics") or []:
            severity = int(d.get("severity") or 1)
            if severity > 2:
                continue
            sev_label = "error" if severity == 1 else "warning"
            line_no = int((((d.get("range") or {}).get("start") or {}).get("line", 0))) + 1
            msg_txt = str(d.get("message") or "").splitlines()[0][:180]
            if msg_txt:
                diags.append(f"{rel_name}:{line_no} [{sev_label}] {msg_txt}")
    return diags


def _run_cli_typecheck_fallback(files: list[Path], root: Path) -> list[str]:
    issues: list[str] = []
    py_files = [str(p) for p in files if p.suffix == ".py" and p.is_file()]
    if py_files and shutil.which("pyright"):
        try:
            proc = subprocess.run(
                ["pyright", "--outputjson", *py_files[:12]],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=8.0,
            )
            data = json.loads(proc.stdout or "{}")
            for d in data.get("generalDiagnostics") or []:
                if str(d.get("severity") or "").lower() not in ("error", "warning"):
                    continue
                fname = os.path.relpath(str(d.get("file") or ""), root)
                line_no = int((((d.get("range") or {}).get("start") or {}).get("line", 0))) + 1
                msg_txt = str(d.get("message") or "").splitlines()[0][:180]
                issues.append(f"{fname}:{line_no} [{d.get('severity')}] {msg_txt}")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    go_files = [p for p in files if p.suffix == ".go" and p.is_file()]
    if go_files and (root / "go.mod").is_file() and shutil.which("go"):
        try:
            proc = subprocess.run(
                ["go", "vet", "./..."],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "go vet failed").strip()
                issues.extend(err.splitlines()[:8])
        except (OSError, subprocess.TimeoutExpired):
            pass
    return issues


def diagnose_workspace_targets(
    paths: Iterable[str | os.PathLike[str]],
    *,
    cwd: str | None = None,
    use_lsp: bool = True,
) -> tuple[bool, str]:
    """Run web cross-file checks plus available LSP/typecheck diagnostics on `paths`.

    Returns `(ok, diagnostic_text)` where `ok=False` only when blocking errors/mismatches are found.
    """
    resolved: list[Path] = []
    for p in paths:
        s = str(p or "").strip()
        if not s:
            continue
        cand = resolve_cwd_path(s, cwd)
        if cand.exists():
            resolved.append(cand.resolve())
    if not resolved:
        return True, ""

    root = _find_project_root(resolved, cwd=cwd)
    findings: list[str] = []

    web_issues = check_web_crossfile_semantics(resolved, cwd=str(root))
    findings.extend(web_issues)

    file_targets = [p for p in resolved if p.is_file()]
    if not file_targets:
        _, js_files = _collect_project_web_files(root, max_files=24)
        file_targets = js_files[:8]

    if use_lsp and file_targets:
        by_cmd: dict[tuple[str, ...], list[Path]] = {}
        fallback_files: list[Path] = []
        for fpath in file_targets:
            lang_id = _LANG_IDS.get(fpath.suffix.lower())
            warm_client = _LSP_POOL.get(root, lang_id) if lang_id else None
            if warm_client is not None:
                try:
                    findings.extend(warm_client.diagnostics_for(fpath))
                    continue
                except LspError:
                    pass
            cmd = _find_lsp_command(fpath.suffix.lower())
            if cmd:
                by_cmd.setdefault(tuple(cmd), []).append(fpath)
            else:
                fallback_files.append(fpath)
        for cmd_tuple, group in by_cmd.items():
            findings.extend(_run_lsp_diagnostics_with_server(group, root, list(cmd_tuple)))
        if fallback_files:
            findings.extend(_run_cli_typecheck_fallback(fallback_files, root))

    deduped = list(dict.fromkeys(x.strip() for x in findings if x.strip()))
    if not deduped:
        return True, ""
    has_blocking = bool(web_issues) or any("[error]" in item.lower() or "missing" in item.lower() for item in deduped)
    summary = "\n".join(f"- {item}" for item in deduped[:16])
    return (not has_blocking), summary


def dispatch_native_lsp(line: str, cwd: str | None = None) -> str | None:
    """Handle `[tool] diag [paths...]` native diagnostic requests."""
    stripped = (line or "").strip()
    if stripped != "[tool] diag" and not stripped.startswith("[tool] diag "):
        return None
    raw_args = stripped[len("[tool] diag") :].strip()
    if raw_args:
        targets = [tok.strip().strip("'\"") for tok in raw_args.replace(",", " ").split() if tok.strip()]
    else:
        targets = [cwd or "."]
    ok, diag_text = diagnose_workspace_targets(targets, cwd=cwd, use_lsp=True)
    if not diag_text:
        return "diag: clean (0 cross-file web or LSP errors found)"
    prefix = "error: diagnostics found:" if not ok else "diag warnings:"
    return f"{prefix}\n{diag_text}"
