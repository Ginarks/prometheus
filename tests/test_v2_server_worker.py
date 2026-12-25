"""Unit tests for server EPERM/503 handling and TaskWorker error traceback telemetry."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest import mock

from core.state import AgentState
from engine import server
from engine.events import EventBus, read_recent_events
from engine.server import LlamaServerManager, ServerError, _find_llama_pids_on_port, get_health_status, stop_process
from engine.worker import TaskWorker


class TestServerProcessAnd503Handling(unittest.TestCase):
    def test_stop_process_handles_permission_error_gracefully(self) -> None:
        with mock.patch("engine.server.os.kill", side_effect=PermissionError(1, "Operation not permitted")):
            self.assertFalse(stop_process(pid=999999, timeout=0.05))

    def test_find_llama_pids_ignores_non_llama_socket_and_other_cmdline_processes(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        try:
            port = int(sock.getsockname()[1])
            # Current python process owns the listening socket, not llama-server,
            # so _find_llama_pids_on_port must return [] rather than scanning arbitrary PIDs.
            self.assertEqual(_find_llama_pids_on_port(port), [])
        finally:
            sock.close()

    def test_ensure_tier_waits_for_http_503_loading_model_and_adopts(self) -> None:
        health_calls = 0

        class _LoadingHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                nonlocal health_calls
                if self.path == "/health":
                    health_calls += 1
                    if health_calls <= 2:
                        body = json.dumps(
                            {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}
                        ).encode("utf-8")
                        self.send_response(503)
                    else:
                        body = json.dumps({"status": "ok"}).encode("utf-8")
                        self.send_response(200)
                elif self.path == "/v1/models":
                    if health_calls <= 2:
                        body = b'{"error":{"code":503,"message":"Loading model"}}'
                        self.send_response(503)
                    else:
                        body = json.dumps({"data": [{"id": "/tmp/xs-model.gguf"}]}).encode("utf-8")
                        self.send_response(200)
                else:
                    body = b"{}"
                    self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args) -> None:
                pass

        srv = HTTPServer(("127.0.0.1", 0), _LoadingHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base_url = f"http://127.0.0.1:{srv.server_port}"
            self.assertEqual(get_health_status(base_url), "loading")
            health_calls = 0  # reset so ensure_tier observes two 503s before 200 OK

            with tempfile.TemporaryDirectory() as tmp:
                mgr = LlamaServerManager(
                    base_url=base_url,
                    start_timeout=2.0,
                    poll_interval=0.02,
                    log_path=Path(tmp) / "llama.log",
                    tier_cmds={"xs": ["llama-server", "-m", "/tmp/xs-model.gguf"]},
                    tier_models={"xs": "/tmp/xs-model.gguf"},
                )
                st = AgentState(cwd=tmp, prefer_device="default", spec_mode="default")
                with mock.patch("engine.server._stop_local_llama_on_port") as stop_orphan:
                    with mock.patch("engine.server.subprocess.Popen") as popen:
                        adopted = mgr.ensure_tier(st, "xs")

                self.assertEqual(adopted, "/tmp/xs-model.gguf")
                stop_orphan.assert_not_called()
                popen.assert_not_called()
                self.assertGreaterEqual(health_calls, 3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_ensure_tier_converts_unexpected_port_os_error_into_server_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = LlamaServerManager(
                base_url="http://127.0.0.1:8089",
                log_path=Path(tmp) / "llama.log",
                tier_cmds={"xs": ["llama-server", "-m", "/tmp/xs-model.gguf"]},
                tier_models={"xs": "/tmp/xs-model.gguf"},
            )
            st = AgentState(cwd=tmp)
            with mock.patch("engine.server._is_local_port_open", return_value=True):
                with mock.patch("engine.server.get_health_status", return_value="unhealthy"):
                    with mock.patch("engine.server.fetch_server_model", return_value=""):
                        with mock.patch.object(mgr, "_is_managed_orphan_on_port", return_value=True):
                            with mock.patch(
                                "engine.server._stop_local_llama_on_port",
                                side_effect=PermissionError(1, "Operation not permitted"),
                            ):
                                with self.assertRaises(ServerError) as ctx:
                                    mgr.ensure_tier(st, "xs")
            self.assertIn("Failed to start llama-server for tier 'xs'", str(ctx.exception))
            self.assertIn("xs", st.failed_tiers)

    def test_external_unmanaged_server_preserved_across_overrides_tier_switches_and_quit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = LlamaServerManager(
                base_url="http://127.0.0.1:8089",
                log_path=Path(tmp) / "llama.log",
                tier_cmds={
                    "xs": ["llama-server", "-m", "/tmp/xs-model.gguf", "--port", "8089"],
                    "caveman": ["llama-server", "-m", "/tmp/caveman-model.gguf", "--port", "8089"],
                },
                tier_models={"xs": "/tmp/xs-model.gguf", "caveman": "/tmp/caveman-model.gguf"},
            )
            # Even with prefer=gpu and spec=ngram, an already-running external server is adopted,
            # preserved across xs -> caveman switches, and never killed on mgr.stop() (/quit).
            st = AgentState(cwd=tmp, prefer_device="gpu", spec_mode="ngram")
            with mock.patch("engine.server._is_local_port_open", return_value=True):
                with mock.patch("engine.server.get_health_status", return_value="ready"):
                    with mock.patch("engine.server.fetch_server_model", return_value="/tmp/external-model.gguf"):
                        with mock.patch("engine.server._stop_local_llama_on_port") as stop_port:
                            with mock.patch("engine.server.stop_process") as stop_proc:
                                with mock.patch("engine.server.subprocess.Popen") as popen:
                                    m1 = mgr.ensure_tier(st, "xs")
                                    m2 = mgr.ensure_tier(st, "caveman")
                                    stopped = mgr.stop(st)

            self.assertEqual(m1, "/tmp/external-model.gguf")
            self.assertEqual(m2, "/tmp/external-model.gguf")
            self.assertFalse(stopped)
            stop_port.assert_not_called()
            stop_proc.assert_not_called()
            popen.assert_not_called()

    def test_stale_or_reused_pid_file_is_rejected_and_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = LlamaServerManager(
                base_url="http://127.0.0.1:8089",
                log_path=Path(tmp) / "llama.log",
            )
            mgr.pid_path.write_text(
                json.dumps({"pid": 99999999, "uid": os.getuid(), "port": 8089, "starttime": "12345"}),
                encoding="utf-8",
            )
            self.assertFalse(mgr._is_managed_orphan_on_port(8089))
            self.assertFalse(mgr.pid_path.exists())

            # Stalestarttime mismatch against a live PID must also fail cleanly (PID reuse guard).
            mgr.pid_path.write_text(
                json.dumps({"pid": os.getpid(), "uid": os.getuid(), "port": 8089, "starttime": "wrong_start"}),
                encoding="utf-8",
            )
            self.assertFalse(mgr._is_managed_orphan_on_port(8089))
            self.assertFalse(mgr.pid_path.exists())


class TestWorkerTracebackTelemetry(unittest.TestCase):
    def test_task_worker_logs_traceback_in_events_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            bus = EventBus(log_path=log_path)
            worker = TaskWorker(event_bus=bus)

            def _explode_inside_do(_ev) -> None:
                raise PermissionError(1, "Operation not permitted")

            worker.submit("do", _explode_inside_do)
            self.assertTrue(worker.wait_idle(timeout=3.0))
            worker.stop(timeout=1.0)

            events = read_recent_events(log_path, limit=10)
            err_events = [e for e in events if e.kind == "error"]
            self.assertEqual(len(err_events), 1)
            ev = err_events[0]
            self.assertEqual(ev.message, "Task failed (do): [Errno 1] Operation not permitted")
            tb = str(ev.data.get("traceback") or "")
            self.assertIn("Traceback (most recent call last):", tb)
            self.assertIn("_explode_inside_do", tb)
            self.assertIn("PermissionError", tb)


if __name__ == "__main__":
    unittest.main()
