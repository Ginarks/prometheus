"""Pure-stdlib stdio MCP (Model Context Protocol) JSON-RPC client bridge."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
from typing import Any

from core.config import _load_toml_table

_SAFE_NAME_RE = re.compile(r"[^a-z0-9_]+")


def _safe_ident(raw: str) -> str:
    return _SAFE_NAME_RE.sub("_", (raw or "").strip().lower()).strip("_") or "tool"


def load_mcp_server_configs(config_path: str | os.PathLike[str] | None = None) -> dict[str, dict[str, Any]]:
    """Load `[mcp.<name>]` / `[mcpServers.<name>]` definitions from config.toml."""
    raw = _load_toml_table(config_path)
    out: dict[str, dict[str, Any]] = {}
    for section_key in ("mcp", "mcpServers"):
        sec = raw.get(section_key)
        if not isinstance(sec, dict):
            continue
        for srv_name, srv_cfg in sec.items():
            if not isinstance(srv_cfg, dict):
                continue
            cmd = str(srv_cfg.get("command") or "").strip()
            if not cmd:
                continue
            if srv_cfg.get("enabled") is False:
                continue
            args = [str(a) for a in (srv_cfg.get("args") or [])]
            env_map = {str(k): str(v) for k, v in (srv_cfg.get("env") or {}).items()}
            out[_safe_ident(str(srv_name))] = {
                "command": cmd,
                "args": args,
                "env": env_map,
                "cwd": str(srv_cfg.get("cwd") or "").strip(),
            }
    return out


class McpError(RuntimeError):
    """Raised when an MCP stdio server fails to start or returns an error."""


class StdioMcpClient:
    """Thread-safe newline-delimited JSON-RPC 2.0 client over subprocess stdio."""

    def __init__(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.name = _safe_ident(name)
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd or None
        self.timeout = float(timeout)
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._tools: list[dict[str, Any]] | None = None
        self._stdout_q: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._dead = False

    def _drain_stdout(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            self._stdout_q.put(None)
            return
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                self._stdout_q.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_q.put(None)

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        """Continuously drain stderr bytes with UTF-8 `errors='replace'` (CowAgent 85eccc176506).

        Prevents child pipe deadlocks and invalid-UTF-8 crashes while keeping a bounded diagnostic tail.
        """
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                raw = stream.readline()
                if not raw:
                    break
                try:
                    txt = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                except Exception:
                    txt = repr(raw)[:120]
                if txt:
                    self._stderr_tail.append(txt[:240])
        except (OSError, ValueError):
            pass

    def recent_stderr(self, limit: int = 5) -> str:
        """Return up to `limit` recent stderr lines captured from the MCP server."""
        if not self._stderr_tail:
            return ""
        items = list(self._stderr_tail)[-max(1, limit) :]
        return " | ".join(items)

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None and not self._dead:
            return
        # Clean up any prior dead handle before respawning (trycua/cua b8299e2ebeeb).
        self.close()
        self._stdout_q = queue.Queue()
        self._stderr_tail.clear()
        self._dead = False
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        try:
            proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=merged_env,
                cwd=self.cwd or None,
            )
        except OSError as exc:
            raise McpError(f"failed to spawn MCP server '{self.name}': {exc}") from exc
        self._proc = proc
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, args=(proc,), name=f"mcp-out-{self.name}", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(proc,), name=f"mcp-err-{self.name}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        resp = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "prometheus", "version": "5.0.0"},
            },
        )
        if "error" in resp:
            self.close()
            raise McpError(f"MCP initialize failed on '{self.name}': {resp['error']}")
        self._notify("notifications/initialized", {})

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        try:
            self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except OSError:
            pass

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None:
            raise McpError(f"MCP server '{self.name}' is not running")
        self._req_id += 1
        rid = self._req_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as exc:
            err_tail = self.recent_stderr(3)
            self._dead = True
            suffix = f" (stderr: {err_tail})" if err_tail else ""
            raise McpError(f"MCP write failed on '{self.name}': {exc}{suffix}") from exc

        # Per-call isolated deadline (affaan-m/ECC cc4a7756af1c): stale replies for older IDs are ignored.
        eff_timeout = max(0.2, float(self.timeout if timeout is None else timeout))
        deadline = time.monotonic() + eff_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                err_tail = self.recent_stderr(3)
                suffix = f" (stderr: {err_tail})" if err_tail else ""
                raise McpError(f"MCP call '{self.name}/{method}' timed out after {eff_timeout:.1f}s{suffix}")
            try:
                raw_line = self._stdout_q.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                continue
            if raw_line is None:
                self._dead = True
                err_tail = self.recent_stderr(3)
                suffix = f" (stderr: {err_tail})" if err_tail else ""
                raise McpError(f"MCP server '{self.name}' closed stdout unexpectedly{suffix}")
            try:
                line = raw_line.decode("utf-8", errors="replace")
                data = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("id") == rid:
                return data

    def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if self._tools is not None and not refresh:
                return list(self._tools)
            self._ensure_started()
            resp = self._rpc("tools/list", {})
            if "error" in resp:
                raise McpError(f"MCP tools/list error on '{self.name}': {resp['error']}")
            tools = list((resp.get("result") or {}).get("tools") or [])
            self._tools = tools
            return list(tools)

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> str:
        with self._lock:
            self._ensure_started()
            resp = self._rpc("tools/call", {"name": tool_name, "arguments": dict(arguments or {})})
            if "error" in resp:
                return f"error: MCP {self.name}/{tool_name}: {resp['error']}"
            res = resp.get("result") or {}
            is_err = bool(res.get("isError", False))
            chunks: list[str] = []
            for item in res.get("content") or []:
                if isinstance(item, dict) and "text" in item:
                    chunks.append(str(item["text"]))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            out = "\n".join(chunks).strip() or json.dumps(res, ensure_ascii=False)
            return f"error: {out}" if is_err and not out.lower().startswith("error:") else out

    def close(self) -> None:
        """Release pipes, process, and reader threads deterministically on every teardown path."""
        proc = self._proc
        self._proc = None
        self._dead = True
        t_out = self._stdout_thread
        t_err = self._stderr_thread
        self._stdout_thread = None
        self._stderr_thread = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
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
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for thr in (t_out, t_err):
            if thr is not None and thr.is_alive() and thr is not threading.current_thread():
                thr.join(timeout=0.5)


def _parse_mcp_arg(raw_arg: str) -> dict[str, Any]:
    txt = (raw_arg or "").strip()
    if not txt:
        return {}
    if txt.startswith("{"):
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    args: dict[str, Any] = {}
    for part in txt.split("|"):
        p = part.strip()
        if "=" in p:
            k, v = p.split("=", 1)
            args[k.strip()] = v.strip()
        elif p and "arg" not in args:
            args["arg"] = p
    return args


class McpManager:
    """Manages configured MCP stdio servers, schema export, and tool dispatch."""

    def __init__(self, configs: dict[str, dict[str, Any]] | None = None) -> None:
        self.configs = load_mcp_server_configs() if configs is None else dict(configs)
        self._clients: dict[str, StdioMcpClient] = {}
        self._tool_map: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def _get_client(self, server_name: str) -> StdioMcpClient:
        if server_name not in self._clients:
            cfg = self.configs[server_name]
            self._clients[server_name] = StdioMcpClient(
                server_name,
                cfg["command"],
                cfg.get("args"),
                env=cfg.get("env"),
                cwd=cfg.get("cwd") or None,
            )
        return self._clients[server_name]

    def discover_tools(self, *, refresh: bool = False) -> dict[str, tuple[str, str, dict[str, Any]]]:
        """Discover tools from all configured MCP servers into `mcp_<srv>_<tool>` map."""
        if self._tool_map and not refresh:
            return dict(self._tool_map)
        mapping: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for srv in sorted(self.configs):
            try:
                tools = self._get_client(srv).list_tools(refresh=refresh)
            except McpError:
                continue
            for tool in tools:
                raw_name = str(tool.get("name") or "").strip()
                if not raw_name:
                    continue
                verb = f"mcp_{srv}_{_safe_ident(raw_name)}"
                mapping[verb] = (srv, raw_name, dict(tool))
        self._tool_map = mapping
        return dict(mapping)

    def openai_tool_schemas(self) -> tuple[dict[str, Any], ...]:
        """Return OpenAI function schemas for all active MCP tools (empty if none configured)."""
        if not self.configs:
            return ()
        mapping = self.discover_tools()
        schemas: list[dict[str, Any]] = []
        for verb, (srv, raw_name, meta) in mapping.items():
            inp = meta.get("inputSchema")
            params = dict(inp) if isinstance(inp, dict) else {"type": "object", "properties": {"arg": {"type": "string"}}}
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": verb,
                        "description": str(meta.get("description") or f"MCP tool {srv}/{raw_name}"),
                        "parameters": params,
                    },
                }
            )
        return tuple(schemas)

    def dispatch_tool(self, line: str) -> str | None:
        """Dispatch `[tool] mcp_<server>_<tool> <json_or_kv>` lines cleanly."""
        stripped = (line or "").strip()
        if not stripped.lower().startswith("[tool] mcp_"):
            return None
        rest = stripped[7:].strip()
        parts = rest.split(maxsplit=1)
        verb = parts[0].lower()
        raw_arg = parts[1] if len(parts) > 1 else ""
        if not self.configs:
            return f"error: MCP server not configured for '{verb}'"
        mapping = self.discover_tools()
        if verb not in mapping:
            return f"error: unknown MCP tool '{verb}'"
        srv, raw_name, _meta = mapping[verb]
        try:
            return self._get_client(srv).call_tool(raw_name, _parse_mcp_arg(raw_arg))
        except McpError as exc:
            return f"error: {exc}"

    def close_all(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()
