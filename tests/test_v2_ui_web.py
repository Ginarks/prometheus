"""Tests for UI polish (dock status divider, ANSI prompt width, /help panel, Tab completion) and v2 web tools."""

from __future__ import annotations

import gzip
import io
import json
import os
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
    classify_privacy_route,
    extract_readable_html,
    fetch_url,
    parse_socks_proxy,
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

    def test_tor_socks5_routing_strict_mode_and_no_local_dns_leak(self):
        self.assertEqual(parse_socks_proxy("socks5h://127.0.0.1:9050"), ("127.0.0.1", 9050, True))
        self.assertIsNone(parse_socks_proxy("none"))

        class _TorOpener:
            def open(self, req, timeout=10.0):
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "results": [
                                {"title": "SearX Result", "url": "https://docs.python.org", "content": "Free via Tor"}
                            ]
                        }
                    ).encode()
                )

        # With GIN_WEB_TOR=required and unreachable proxy -> fails closed
        with mock.patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "", "GIN_WEB_TOR": "required", "GIN_SEARXNG_URL": "http://searx.onion"},
            clear=False,
        ), mock.patch("engine.web_ops.is_tor_proxy_reachable", return_value=False):
            err_res = web_search("python async")
            self.assertIn("error:", err_res)
            self.assertIn("unreachable", err_res)

        # When Tor proxy is reachable -> uses _make_socks_handlers & tags [via tor] without local DNS leak!
        with mock.patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "", "GIN_WEB_TOR": "required", "GIN_SEARXNG_URL": "https://searx.example.org"},
            clear=False,
        ), \
             mock.patch("engine.web_ops.is_tor_proxy_reachable", return_value=True), \
             mock.patch("engine.web_ops.socket.getaddrinfo", side_effect=AssertionError("local DNS leaked")), \
             mock.patch("engine.web_ops._make_socks_handlers", return_value=_TorOpener()):
            u, u_err = validate_public_url("https://python.org/downloads/")
            self.assertIsNotNone(u)
            self.assertIsNone(u_err)
            res = web_search("python async")
            self.assertIn("[via tor | anon]", res)
            self.assertIn("SearX Result", res)

    def test_free_keyless_search_ddg_so_arxiv_and_combined_pipeline(self):
        def _fake_urlopen(req, timeout=10.0):
            url = req.full_url
            if "api.duckduckgo.com" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "Heading": "Asyncio",
                            "AbstractText": "Python asyncio concurrent library.",
                            "AbstractURL": "https://docs.python.org/3/library/asyncio.html",
                            "RelatedTopics": [],
                        }
                    ).encode()
                )
            if "api.stackexchange.com" in url:
                payload = json.dumps(
                    {
                        "items": [
                            {
                                "title": "How to run asyncio without blocking",
                                "link": "https://stackoverflow.com/q/123",
                                "score": 15,
                                "answer_count": 3,
                                "tags": ["python", "asyncio"],
                            }
                        ]
                    }
                ).encode()
                return _FakeHttpResponse(gzip.compress(payload))
            if "export.arxiv.org" in url:
                atom = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<feed xmlns="http://www.w3.org/2005/Atom">'
                    "<entry><title>Small Agents</title><id>https://arxiv.org/abs/2501.0001</id>"
                    "<published>2025-01-01T00:00:00Z</published>"
                    "<summary>Local routing study.</summary></entry></feed>"
                ).encode()
                return _FakeHttpResponse(atom, content_type="application/atom+xml")
            if "hn.algolia.com" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "hits": [
                                {
                                    "title": "Local Async Agent Patterns",
                                    "url": "https://example.org/hn-story",
                                    "points": 95,
                                    "num_comments": 22,
                                }
                            ]
                        }
                    ).encode()
                )
            if "registry.npmjs.org" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "objects": [
                                {
                                    "package": {
                                        "name": "vite",
                                        "version": "6.0.0",
                                        "description": "Next generation frontend tooling",
                                        "links": {"npm": "https://www.npmjs.com/package/vite"},
                                    }
                                }
                            ]
                        }
                    ).encode()
                )
            if "en.wikipedia.org/w/api.php" in url:
                return _FakeHttpResponse(json.dumps({"query": {"search": []}}).encode())
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch.dict(os.environ, {"BRAVE_API_KEY": "", "GIN_SEARXNG_URL": "", "GIN_WEB_TOR": "off"}, clear=False), \
             mock.patch("engine.web_ops.urllib.request.urlopen", side_effect=_fake_urlopen):
            res_combo = web_search("python asyncio nonblocking")
            self.assertIn("free search results", res_combo)
            self.assertIn("Asyncio", res_combo)
            self.assertIn("stackoverflow.com/q/123", res_combo)
            self.assertIn("Local Async Agent Patterns", res_combo)

            reset_web_budget()
            res_arxiv = web_search("arxiv small language model agents")
            self.assertIn("Small Agents (2025-01-01)", res_arxiv)
            self.assertIn("arxiv.org/abs/2501.0001", res_arxiv)

            reset_web_budget()
            res_npm = web_search("npm vite")
            self.assertIn("vite@6.0.0", res_npm)

    def test_privacy_tiered_routing_pii_direct_vs_general_tor(self):
        self.assertEqual(classify_privacy_route("python asyncio cbreak")[0], "tor")
        self.assertEqual(classify_privacy_route("systemd restart pipewire")[0], "tor")
        self.assertEqual(classify_privacy_route("12 rue de la Paix Paris")[0], "direct")
        self.assertEqual(classify_privacy_route("hours near my address")[0], "direct")
        self.assertEqual(classify_privacy_route("alice@example.org contact")[0], "direct")
        self.assertEqual(classify_privacy_route("call +33 6 12 34 56 78")[0], "direct")

        # Even when Tor IS reachable + BRAVE_API_KEY is set:
        # 1) Non-sensitive tech query avoids Brave account linkage & routes free APIs over Tor!
        # 2) Personal address query skips Tor exits & routes direct HTTPS via Brave!
        seen: list[tuple[str, bool]] = []

        class _TorOpener:
            def open(self, req, timeout=10.0):
                seen.append(("tor:" + req.full_url, True))
                return _FakeHttpResponse(json.dumps({"hits": [{"title": "HN", "url": "https://a.example", "points": 5, "num_comments": 1}]}).encode())

        def _direct_urlopen(req, timeout=10.0):
            seen.append(("direct:" + req.full_url, False))
            if "api.search.brave.com" in req.full_url:
                return _FakeHttpResponse(
                    json.dumps({"web": {"results": [{"title": "Local Bakery", "url": "https://maps.example", "description": "Open"}]}}).encode()
                )
            return _FakeHttpResponse(json.dumps({}).encode())

        with mock.patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "secret-test-key", "GIN_SEARXNG_URL": "", "GIN_WEB_TOR": "required"},
            clear=False,
        ), mock.patch("engine.web_ops.is_tor_proxy_reachable", return_value=True), \
             mock.patch("engine.web_ops._make_socks_handlers", return_value=_TorOpener()), \
             mock.patch("engine.web_ops.urllib.request.urlopen", side_effect=_direct_urlopen):
            res_tech = web_search("python asyncio nonblocking")
            self.assertIn("[via tor | anon]", res_tech)
            self.assertFalse(any("api.search.brave.com" in u for u, _ in seen))

            seen.clear()
            reset_web_budget()
            res_pii = web_search("pharmacy near 12 rue de la Paix Paris")
            self.assertIn("[direct | pii:street-address]", res_pii)
            self.assertIn("Local Bakery", res_pii)
            self.assertTrue(all(not used_tor for _, used_tor in seen))

        self.assertIn("free_apis=ddg,stackexchange(so+unix)", web_search("status"))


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
                self.assertIn("gintools v5.2 Commands", help_out)
                self.assertIn("Plan & Exec", help_out)
                self.assertIn("/cancel", help_out)
                self.assertIn("cwd:", session.build_dock_status())
            finally:
                session.worker.stop()

    def test_write_above_prompt_preserves_brackets_and_dock_disables_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                status_line_fn=lambda: "cwd:/tmp/proj | autonomous | xs● | plan:6/6 (done)",
                history_path=Path(tmp) / "hist.txt",
            )
            term._get_term_size = lambda: (60, 24)  # type: ignore[method-assign]
            term._active = True
            with term._io_lock:
                term._setup_dock_locked(clear_screen=True)
            term.write_above_prompt("  [thoughts] enabled")
            term.write_above_prompt("  [tool] run echo hi")
            rendered = out_buf.getvalue()
            self.assertIn("[thoughts] enabled", rendered)
            self.assertIn("[tool] run echo hi", rendered)
            self.assertIn("\x1b[?7l", rendered)
            self.assertIn("\x1b[?7h", rendered)

    def test_general_query_skips_stackoverflow_and_cascade_uses_one_budget(self):
        seen_urls: list[str] = []

        def _fake_urlopen(req, timeout=10.0):
            url = req.full_url
            seen_urls.append(url)
            if "api.duckduckgo.com" in url:
                return _FakeHttpResponse(json.dumps({"RelatedTopics": []}).encode())
            if "wikipedia.org/w/api.php" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {"query": {"search": [{"title": "List of cat breeds", "snippet": "Domestic cat breeds"}]}}
                    ).encode()
                )
            if "api.stackexchange.com" in url or "hn.algolia.com" in url:
                raise AssertionError(f"Non-tech query unexpectedly hit dev API: {url}")
            return _FakeHttpResponse(json.dumps({}).encode())

        reset_web_budget()
        with mock.patch.dict(os.environ, {"BRAVE_API_KEY": "", "GIN_SEARXNG_URL": "", "GIN_WEB_TOR": "off"}), \
             mock.patch("engine.web_ops.urllib.request.urlopen", side_effect=_fake_urlopen):
            for _ in range(5):
                res = web_search('"cat breeds different types"')
                self.assertIn("List of cat breeds", res)
                self.assertNotIn("web lookup limit reached", res)
        self.assertFalse(any("stackexchange" in u or "algolia" in u for u in seen_urls))

    def test_tab_completer_handles_trailing_spaces_without_unpack_error(self):
        self.assertEqual(default_slash_completer("/thoughts "), ["on", "off"])
        self.assertEqual(default_slash_completer("/thoughts  "), ["on", "off"])
        self.assertEqual(default_slash_completer("/thoughts o"), ["on", "off"])
        self.assertEqual(default_slash_completer("/thoughts on "), [])

        with tempfile.TemporaryDirectory() as tmp:
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=io.StringIO(),
                history_path=Path(tmp) / "hist.txt",
            )
            term.feed_text("/thoughts  \t")
            self.assertEqual(term.current_buffer, "/thoughts  o")
            term2 = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=io.StringIO(),
                history_path=Path(tmp) / "hist2.txt",
            )
            term2.feed_text("/autonomy c\t")
            self.assertEqual(term2.current_buffer, "/autonomy cautious ")

    def test_live_tps_streaming_and_responsive_terminal_scaling(self):
        from unittest import mock as _mock
        import cli
        from core.state import AgentState, default_plan
        from engine.chat_client import stream_llama_chat
        from engine.router import MODEL_XS
        from engine.server import LlamaServerManager
        from ui.tui import build_plan_table, build_status_text

        sse_frames = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"timings":{"predicted_n":12,"predicted_per_second":48.5}}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def __iter__(self):
                return iter(sse_frames)

        seen_tps: list[tuple[float, int, bool]] = []
        with _mock.patch("engine.chat_client.urllib.request.urlopen", return_value=_FakeResp()):
            reply, reason = stream_llama_chat(
                "http://127.0.0.1:8080",
                MODEL_XS,
                [{"role": "user", "content": "hi"}],
                suppress_stream=True,
                on_tps=lambda tps, n, active: seen_tps.append((tps, n, active)),
            )
        self.assertEqual(reply, "hello world")
        self.assertEqual(reason, "stop")
        self.assertTrue(seen_tps)
        self.assertEqual(seen_tps[-1], (48.5, 12, False))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_buf = io.StringIO()
            sizes = [(120, 30), (54, 14), (90, 4)]
            resize_events: list[tuple[int, int]] = []

            class _ResizableTerm(AsyncTerminal):
                def _get_term_size(self) -> tuple[int, int]:
                    return sizes[0]

            term = _ResizableTerm(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                history_path=tmp_dir / "h.txt",
                on_resize_fn=lambda c, r: resize_events.append((c, r)),
            )
            term._active = True
            with term._io_lock:
                term._setup_dock_locked(clear_screen=True)
            self.assertEqual(term._cols, 120)
            self.assertEqual(term.console.width, 120)
            self.assertTrue(term._dock_active)

            # Simulate shrink + SIGWINCH + live t/s dock update
            sizes[0] = (54, 14)
            term._handle_sigwinch(28, None)

            mgr = _mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True
            st = AgentState(cwd=str(tmp_dir), autonomy="unleashed", active_server_pid=99, active_server_model=MODEL_XS)
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=lambda _m, _d: ("ok", "stop"),
                tool_fn=lambda _r, _s: None,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                out=out_buf,
                async_term=term,
            )
            term.status_line_fn = session.build_dock_status
            term.on_resize_fn = session._on_term_resize
            session._on_stream_tps(42.6, 20, True)

            self.assertEqual(term._cols, 54)
            self.assertEqual(session.ui.console.width, 54)
            narrow_dock = session.build_dock_status(54)
            self.assertIn("42.6t/s*", narrow_dock)
            self.assertIn("xs●", narrow_dock)
            self.assertIn("p:0/0", narrow_dock)
            self.assertNotIn("cwd:", narrow_dock)

            wide_dock = session.build_dock_status(130)
            self.assertIn("cwd:", wide_dock)
            self.assertIn("unleashed", wide_dock)
            self.assertIn("42.6t/s*", wide_dock)

            # Rows dropping below 6 cleanly disables scroll-region dock and notifies session resize handler
            sizes[0] = (90, 4)
            term._handle_sigwinch(28, None)
            term.refresh_dock()
            self.assertFalse(term._dock_active)
            self.assertEqual(term._cols, 90)
            self.assertEqual(session.ui.console.width, 90)
            self.assertIn((120, 30), resize_events)

            # Rich status bar + plan table scale cleanly & render depth/tps
            plan = default_plan("Demo", ["Parent milestone", "Child task"])
            plan["steps"][0]["status"] = "expanded"
            plan["steps"][1]["depth"] = 1
            st_txt = build_status_text(st, plan, {}, server_online=True, tps=42.6, tps_active=True, max_width=65)
            self.assertIn("42.6t/s*", st_txt.plain)
            tbl_narrow = build_plan_table(plan, max_width=65)
            self.assertEqual(len(tbl_narrow.columns), 3)
            tbl_wide = build_plan_table(plan, max_width=110)
            self.assertEqual(len(tbl_wide.columns), 4)


if __name__ == "__main__":
    unittest.main()
