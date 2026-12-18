"""Tests for UI polish (dock status divider, ANSI prompt width, /help panel, Tab completion) and v2 web tools."""

from __future__ import annotations

import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock
import urllib.error

import cli
from core.state import AgentState, default_plan, save_plan
from engine.adapters import make_tool_fn
from engine.web_ops import (
    extract_readable_html,
    fetch_url,
    reset_web_budget,
    validate_public_url,
    web_search,
)
from ui.async_term import AsyncTerminal, _visible_len, default_slash_completer
from ui.tui import RichUI


class _FakeHttpResponse:
    def __init__(self, body: bytes, *, content_type: str = "application/json") -> None:
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": content_type}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args) -> None:
        pass


class TestV2WebOps(unittest.TestCase):
    def setUp(self) -> None:
        reset_web_budget()

    def test_extract_readable_html_skips_long_head_scripts_and_keeps_article(self):
        noise_css = "/* css */ .a { color: red; } " * 150
        html = (
            f"<html><head><title>Gin Docs</title><style>{noise_css}</style>"
            f"<script>var x = {'1' * 1000};</script></head>"
            f"<body><main><h1>Architecture</h1><p>Async IO works cleanly.</p></main></body></html>"
        )
        self.assertGreater(len(html), 4000)
        text = extract_readable_html(html, max_chars=500)
        self.assertIn("Gin Docs", text)
        self.assertIn("Architecture", text)
        self.assertIn("Async IO works cleanly.", text)
        self.assertNotIn("color: red", text)
        self.assertNotIn("var x", text)

    def test_validate_public_url_blocks_private_and_dns_rebound_ips(self):
        for bad in (
            "file:///etc/passwd",
            "http://127.0.0.1:8080/health",
            "http://10.0.0.5/admin",
            "http://169.254.169.254/latest/meta-data",
            "http://100.64.1.2/",
            "http://user:pass@example.com/",
        ):
            u, err = validate_public_url(bad, resolve_dns=False)
            self.assertIsNone(u)
            self.assertIn("error:", str(err))

        with mock.patch(
            "engine.web_ops.socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
        ):
            u, err = validate_public_url("https://rebind.example.com/data", resolve_dns=True)
            self.assertIsNone(u)
            self.assertIn("blocked IP", str(err))

    def test_web_pypi_wiki_gh_and_antibot_status_handling(self):
        def _fake_urlopen(req, timeout=10.0):
            url = req.full_url
            if "pypi.org/pypi/rich/json" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "info": {
                                "name": "rich",
                                "version": "15.0.0",
                                "requires_python": ">=3.8",
                                "summary": "Render rich text in terminals",
                                "home_page": "https://github.com/Textualize/rich",
                            }
                        }
                    ).encode()
                )
            if "wikipedia.org/api/rest_v1/page/summary/Python" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "title": "Python (programming language)",
                            "extract": "High-level programming language.",
                            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Python"}},
                        }
                    ).encode()
                )
            if "api.github.com/repos/owner/repo" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "full_name": "owner/repo",
                            "stargazers_count": 42,
                            "language": "Python",
                            "license": {"spdx_id": "MIT"},
                            "default_branch": "main",
                            "description": "Fast local agent",
                            "html_url": "https://github.com/owner/repo",
                        }
                    ).encode()
                )
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

        with mock.patch("engine.web_ops.urllib.request.urlopen", side_effect=_fake_urlopen):
            res_pypi = web_search("pypi rich")
            self.assertIn("rich==15.0.0", res_pypi)
            self.assertIn("Render rich text", res_pypi)

            res_wiki = web_search("wiki Python")
            self.assertIn("Python (programming language)", res_wiki)

            res_gh = web_search("gh owner/repo")
            self.assertIn("owner/repo (★42 | Python | license=MIT", res_gh)

            res_block = web_search("wiki Blocked")
            self.assertIn("HTTP 403", res_block)

    def test_fetch_tool_saves_relative_to_cwd_with_clean_html_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            tool_fn = make_tool_fn(allow_path=tmp_dir / "allow.txt")

            html_bytes = b"<html><head><style>.x{}</style></head><body><h1>Hello</h1><p>Body text.</p></body></html>"

            class _Opener:
                def open(self, req, timeout=15):
                    return _FakeHttpResponse(html_bytes, content_type="text/html; charset=utf-8")

            with mock.patch("engine.web_ops.socket.getaddrinfo", return_value=[]), \
                 mock.patch("engine.web_ops.urllib.request.build_opener", return_value=_Opener()):
                res = tool_fn("[tool] fetch https://example.com/guide.html saved_doc.html", st)

            self.assertIsNotNone(res)
            assert res is not None
            self.assertFalse(res.failed)
            saved = tmp_dir / "saved_doc.html"
            self.assertTrue(saved.is_file())
            self.assertIn("Hello", res.output)
            self.assertIn("Body text.", res.output)
            self.assertNotIn("<style>", res.output)


class TestV2UIPolish(unittest.TestCase):
    def test_status_divider_and_ansi_prompt_cursor_column(self):
        self.assertEqual(_visible_len("\x1b[1;34mgin>\x1b[0m "), 5)
        with tempfile.TemporaryDirectory() as tmp:
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                prompt_fn=lambda: "\x1b[1;34mgin>\x1b[0m ",
                status_line_fn=lambda: "cwd:/tmp/proj | autonomous | xs | plan:1/3",
                history_path=Path(tmp) / "hist.txt",
            )
            term._get_term_size = lambda: (70, 24)  # type: ignore[method-assign]
            term._active = True
            with term._io_lock:
                term._setup_dock_locked(clear_screen=True)

            rendered = out_buf.getvalue()
            self.assertIn("cwd:/tmp/proj | autonomous | xs | plan:1/3", rendered)
            # Visible prompt len is 5 ("gin> "), so cursor_col must be 6!
            self.assertIn("\x1b[24;6H", rendered)

    def test_cancel_tab_completion_and_grouped_help_panel(self):
        self.assertIn("/cancel", default_slash_completer("/ca"))
        self.assertIn("/stop", default_slash_completer("/st"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = io.StringIO()
            ui = RichUI(out=out, force_rich_live=False)
            async_term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out,
                history_path=tmp_dir / "hist.txt",
            )
            save_plan(default_plan("Check UI", ["Step 1"]), tmp_dir / "plan.json")
            session = cli.ReplSession(
                state=AgentState(cwd=str(tmp_dir), autonomy="autonomous"),
                chat_fn=lambda m, d: ("ok", "stop"),
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                out=out,
                ui=ui,
                async_term=async_term,
            )
            try:
                self.assertTrue(session.handle_line("/help"))
                help_out = out.getvalue()
                self.assertIn("gintools v2 Commands", help_out)
                self.assertIn("Plan & Exec", help_out)
                self.assertIn("/cancel", help_out)
                self.assertIn("cwd:", session.build_dock_status())
            finally:
                session.worker.stop()


if __name__ == "__main__":
    unittest.main()
