"""Tests for the warm persistent stdio JSON-RPC LSP client cache."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import lsp_ops
from engine.lsp_ops import LspClient, LspClientPool, LspError, diagnose_workspace_targets, shutdown_all_lsp_clients

FAKE_SERVER = r'''"""Minimal stdio LSP server used by tests/test_v2_lsp_client.py."""
import json
import os
import sys

SILENT = set((os.environ.get("FAKE_LSP_SILENT") or "").split(","))
SILENT.discard("")


def send(payload):
    body = json.dumps(payload).encode("utf-8")
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    sys.stdout.buffer.flush()


def read_msg():
    length = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    body = sys.stdin.buffer.read(length)
    try:
        return json.loads(body)
    except ValueError:
        return {}


def main():
    while True:
        msg = read_msg()
        if msg is None:
            return
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"capabilities": {"textDocumentSync": 1}}})
        elif method == "shutdown":
            send({"jsonrpc": "2.0", "id": mid, "result": None})
        elif method == "exit":
            return
        elif method in SILENT:
            continue
        elif method in ("textDocument/didOpen", "textDocument/didChange"):
            doc = (msg.get("params") or {}).get("textDocument") or {}
            uri = doc.get("uri") or ""
            ver = doc.get("version") or 1
            send({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "diagnostics": [
                        {
                            "range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 1}},
                            "severity": 1,
                            "message": f"synthetic problem v{ver}",
                        }
                    ],
                },
            })
        elif method == "textDocument/documentSymbol":
            send({"jsonrpc": "2.0", "id": mid, "result": [{"name": "foo", "kind": 12}]})
        elif method == "textDocument/references":
            uri = (((msg.get("params") or {}).get("textDocument") or {}).get("uri")) or ""
            send({"jsonrpc": "2.0", "id": mid, "result": [{"uri": uri, "range": {"start": {"line": 1, "character": 0}}}]})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {"echo": method, "params": msg.get("params")}})


main()
'''


def _wait_dead(client: LspClient, limit: float = 5.0) -> None:
    deadline = time.monotonic() + limit
    while client.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)


class LspClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.server_script = self.tmp_path / "fake_lsp_server.py"
        self.server_script.write_text(FAKE_SERVER, encoding="utf-8")
        self.server_cmd = [sys.executable, str(self.server_script)]
        self.workspace = self.tmp_path / "ws"
        self.workspace.mkdir()
        self.diag_file = self.workspace / "mod.py"
        self.diag_file.write_text("a = 1\nx\n", encoding="utf-8")

    def tearDown(self) -> None:
        shutdown_all_lsp_clients()
        self._tmp.cleanup()

    def _client(self, **kwargs) -> LspClient:
        return LspClient(self.workspace, "python", list(self.server_cmd), **kwargs)

    def test_client_start_is_idempotent_and_warm(self) -> None:
        client = self._client()
        try:
            client.start()
            self.assertIsNotNone(client.proc)
            pid = client.proc.pid  # type: ignore[union-attr]
            self.assertTrue(client.is_alive())
            client.start()
            self.assertTrue(client.is_alive())
            self.assertEqual(client.proc.pid, pid)  # type: ignore[union-attr]
        finally:
            client.close()
        _wait_dead(client)
        self.assertFalse(client.is_alive())

    def test_request_and_notify_roundtrip(self) -> None:
        client = self._client()
        try:
            resp = client.request("workspace/symbol", {"query": "abc"})
            self.assertIsInstance(resp["id"], int)
            self.assertEqual(resp["result"]["echo"], "workspace/symbol")
            self.assertEqual(resp["result"]["params"], {"query": "abc"})
            client.notify("workspace/didChangeWatchedFiles", {"changes": []})
            self.assertEqual(client.request("workspace/symbol", {})["result"]["echo"], "workspace/symbol")
        finally:
            client.close()

    def test_open_sync_symbols_references_and_diagnostics(self) -> None:
        client = self._client()
        try:
            uri = client.open_document(self.diag_file)
            self.assertEqual(uri, self.diag_file.resolve().as_uri())
            self.assertEqual(client.open_document(self.diag_file), uri)

            # Drain first publishDiagnostics before sync bump test via sync_document
            uri2, ver2 = client.sync_document(self.diag_file, "a = 2\ny\n")
            self.assertEqual(uri2, uri)
            self.assertEqual(ver2, 2)

            client.close()
            msgs_v1 = client.diagnostics_for(self.diag_file)
            self.assertTrue(any("mod.py:2 [error] synthetic problem v1" in m for m in msgs_v1), msgs_v1)

            msgs_v2 = client.diagnostics_for(self.diag_file)
            self.assertTrue(any("synthetic problem v2" in m for m in msgs_v2), msgs_v2)

            syms = client.document_symbols(self.diag_file)
            self.assertEqual(syms[0]["name"], "foo")

            refs = client.references(self.diag_file, 1, 0)
            self.assertEqual(refs[0]["uri"], uri)

            with self.assertRaises(LspError):
                client.open_document(self.workspace / "nope.py")
        finally:
            client.close()

    def test_request_timeout_and_restart_after_close(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_LSP_SILENT": "workspace/symbol"}):
            client = self._client(timeout=0.2)
            try:
                started = time.monotonic()
                with self.assertRaises(LspError) as ctx:
                    client.request("workspace/symbol", {})
                self.assertIn("tim", str(ctx.exception).lower())
                self.assertLess(time.monotonic() - started, 5.0)
            finally:
                client.close()

        client2 = self._client()
        try:
            client2.start()
            first = client2.proc.pid  # type: ignore[union-attr]
            client2.close()
            res = client2.request("workspace/symbol", {})["result"]
            self.assertEqual(res["echo"], "workspace/symbol")
            self.assertNotEqual(client2.proc.pid, first)  # type: ignore[union-attr]
        finally:
            client2.close()

    def test_key_normalization_and_missing_binary(self) -> None:
        dotted = LspClient(str(self.workspace / "."), "Python", list(self.server_cmd))
        plain = LspClient(str(self.workspace), "python", list(self.server_cmd))
        self.assertEqual(dotted.key, plain.key)
        self.assertEqual(dotted.key, (str(self.workspace.resolve()), "python"))

        bad = LspClient(self.workspace, "python", ["definitely-not-a-real-lsp-binary-xyz"])
        try:
            with self.assertRaises(LspError):
                bad.start()
        finally:
            bad.close()

    def test_pool_reuse_concurrency_idle_eviction_and_shutdown(self) -> None:
        pool = LspClientPool(idle_timeout_s=0.05)
        with mock.patch.object(lsp_ops, "_find_lsp_command_for_language", return_value=list(self.server_cmd)):
            try:
                first = pool.get(str(self.workspace / "./"), "python")
                self.assertIsNotNone(first)
                self.assertIs(pool.get(str(self.workspace), "python"), first)
                self.assertEqual(pool.keys(), [first.key])  # type: ignore[union-attr]

                # Concurrent gets resolve same warm client
                seen: list[object] = []
                lock = threading.Lock()

                def _worker() -> None:
                    c = pool.get(str(self.workspace), "python")
                    with lock:
                        seen.append(c)

                threads = [threading.Thread(target=_worker) for _ in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(len({id(c) for c in seen}), 1)

                # Idle eviction drops aged clients cleanly
                time.sleep(0.08)
                evicted = pool.evict_idle()
                self.assertEqual(evicted, 1)
                self.assertEqual(pool.keys(), [])
                _wait_dead(first)  # type: ignore[arg-type]
                self.assertFalse(first.is_alive())  # type: ignore[union-attr]

                py = pool.get(str(self.workspace), "python")
                ts = pool.get(str(self.workspace), "typescript")
                self.assertEqual(len(pool.keys()), 2)
                self.assertIsNotNone(py)
                self.assertIsNotNone(ts)
            finally:
                pool.close_all()
        self.assertEqual(pool.keys(), [])

    def test_pool_missing_or_failing_server_returns_none_and_diagnose_uses_pool(self) -> None:
        pool = LspClientPool()
        with mock.patch.object(lsp_ops, "_find_lsp_command_for_language", return_value=None):
            self.assertIsNone(pool.get(str(self.workspace), "python"))
        with mock.patch.object(lsp_ops, "_find_lsp_command_for_language", return_value=["definitely-not-real-lsp-xyz"]):
            self.assertIsNone(pool.get(str(self.workspace), "python"))
        pool.close_all()

        with mock.patch.object(lsp_ops, "_find_lsp_command_for_language", return_value=list(self.server_cmd)):
            ok, text = diagnose_workspace_targets([self.diag_file], cwd=str(self.workspace), use_lsp=True)
            self.assertFalse(ok)
            self.assertIn("synthetic problem", text)
            self.assertGreaterEqual(len(lsp_ops._LSP_POOL.keys()), 1)
            shutdown_all_lsp_clients()
            self.assertEqual(lsp_ops._LSP_POOL.keys(), [])

        self.assertTrue(shutil.which(self.server_cmd[0]) or Path(self.server_cmd[0]).exists())


if __name__ == "__main__":
    unittest.main()
