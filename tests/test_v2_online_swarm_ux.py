"""Tests for opt-in VPN-guarded online/hybrid routing, Swarm telemetry, @file#L.. commands, and Whisper fixes."""

from __future__ import annotations

import os
import io
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from cli import ReplSession
from core.settings import sanitize_settings
from core.state import AgentState, default_plan
from engine.chat_client import make_chat_fn
from engine.cmd_media import handle_preview_cmd, handle_view_cmd, handle_voice_cmd, parse_path_and_lines
from engine.cmd_registry import complete_slash_line
from engine.media_ops import _transcribe_wav_file, _whisper_env
from engine.remote import (
    list_known_remote_models,
    parse_balance_usd,
    recommend_remote_swarm_workers,
    resolve_remote_target,
    sanitize_messages_for_remote,
    save_cached_remote_models,
    should_strip_remote_memories,
    verify_vpn_guard,
)
from engine.router import RouteDecision
from engine.swarm import _SwarmTelemetry, race_best_of_n_step
from ui.async_term import AsyncTerminal
from ui.tui import build_status_text


class OnlineAndPrivacyTests(unittest.TestCase):
    def test_resolve_remote_target_offline_hybrid_online(self) -> None:
        self.assertIsNone(resolve_remote_target("xl", online_mode="offline"))
        self.assertIsNone(resolve_remote_target("xs", online_mode="hybrid"))
        self.assertIsNone(resolve_remote_target("caveman", online_mode="hybrid"))
        xl_hyb = resolve_remote_target("xl", online_mode="hybrid", remote_model_override="TEE/llama3-3-70b")
        self.assertIsNotNone(xl_hyb)
        assert xl_hyb is not None
        self.assertEqual(xl_hyb.model_id, "TEE/llama3-3-70b")
        cav_on = resolve_remote_target("caveman", online_mode="online", lane="coding")
        self.assertIsNotNone(cav_on)
        assert cav_on is not None
        self.assertTrue(cav_on.is_remote)

    def test_sanitize_messages_redacts_secrets_and_strips_long_term_memories(self) -> None:
        sys_prompt = (
            "Base system instructions\n\n"
            "# memory.md (reference excerpt)\nsecret personal preference and wallet note\n\n"
            "# state.md (capped at 4000 chars)\n## Active Plan\n- step 1\n\n"
            "# recalled memories (FTS5)\n- [private] seed hint\n\n"
            "# known failure patterns\n- syntax error"
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "key is sk-nano-abc1234567890123456 and GIN_REMOTE_API_KEY=topsecret123"},
            {"role": "assistant", "content": "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----"},
        ]
        cleaned, count = sanitize_messages_for_remote(msgs, strip_memories=True)
        self.assertGreaterEqual(count, 5)
        self.assertIn("Base system instructions", cleaned[0]["content"])
        self.assertIn("## Active Plan", cleaned[0]["content"])
        self.assertNotIn("# known failure patterns", cleaned[0]["content"])
        self.assertNotIn("secret personal preference", cleaned[0]["content"])
        self.assertNotIn("seed hint", cleaned[0]["content"])
        self.assertNotIn("sk-nano-abc1234567890123456", cleaned[1]["content"])
        self.assertNotIn("topsecret123", cleaned[1]["content"])
        self.assertNotIn("AAAA", cleaned[2]["content"])

        allowed, _ = sanitize_messages_for_remote(msgs, strip_memories=False)
        self.assertIn("secret personal preference", allowed[0]["content"])
        self.assertIn("seed hint", allowed[0]["content"])

    def test_should_strip_remote_memories_allows_tee_by_default(self) -> None:
        self.assertFalse(should_strip_remote_memories("tee", "TEE/llama3-3-70b"))
        self.assertTrue(should_strip_remote_memories("tee", "deepseek/deepseek-reasoner"))
        self.assertTrue(should_strip_remote_memories("strip", "TEE/llama3-3-70b"))
        self.assertFalse(should_strip_remote_memories("allow", "deepseek/deepseek-reasoner"))

    def test_native_remember_never_stores_raw_api_keys(self) -> None:
        from engine.memory_ops import native_recall, native_remember

        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "mem.db"
            res = native_remember("fact | api | token is sk-nano-supersecretvalue12345", db_path=db_p)
            self.assertNotIn("sk-nano-supersecretvalue12345", res)
            recalled = native_recall("api", db_path=db_p)
            self.assertNotIn("sk-nano-supersecretvalue12345", recalled)
            self.assertIn("[REDACTED_API_KEY]", recalled)

    def test_verify_vpn_guard_mullvad_fail_closed(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/mullvad"):
            cp_conn = subprocess.CompletedProcess(["mullvad", "status"], 0, stdout="Connected to se-got-wg-001\n", stderr="")
            with mock.patch("subprocess.run", return_value=cp_conn):
                ok, _ = verify_vpn_guard("mullvad")
                self.assertTrue(ok)
            cp_disc = subprocess.CompletedProcess(["mullvad", "status"], 0, stdout="Disconnected\n", stderr="")
            with mock.patch("subprocess.run", return_value=cp_disc):
                ok2, _ = verify_vpn_guard("mullvad")
                self.assertFalse(ok2)

    def test_verify_vpn_guard_tor_socks5_handshake(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _serve() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.recv(8)
                conn.sendall(b"\x05\x00")

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        try:
            with mock.patch.dict("os.environ", {"GIN_REMOTE_TOR_PROXY": f"socks5h://127.0.0.1:{port}"}):
                ok, msg = verify_vpn_guard("tor")
            self.assertTrue(ok)
            self.assertIn(str(port), msg)
        finally:
            srv.close()
            t.join(timeout=1.0)

    def test_make_chat_fn_hybrid_routes_xl_remote_without_touching_local_server(self) -> None:
        state = AgentState(cwd="/tmp")
        srv_mgr = mock.MagicMock()
        srv_mgr.base_url = "http://127.0.0.1:8080"
        srv_mgr.check_health.return_value = True

        captured: dict[str, object] = {}

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __iter__(self):
                lines = [
                    b'data: {"choices":[{"delta":{"content":"remote ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":4}}\n',
                    b"data: [DONE]\n",
                ]
                return iter(lines)

        def _fake_open(req, *, timeout=45.0, require_vpn="off"):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["vpn"] = require_vpn
            return _FakeResp()

        with mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-nano-testsecret12345"}):
            with mock.patch("engine.chat_client.open_remote_request", side_effect=_fake_open):
                chat_fn = make_chat_fn(
                    state,
                    srv_mgr,
                    online_mode="hybrid",
                    require_vpn="mullvad",
                    remote_lane="coding",
                    suppress_stream=True,
                    use_heartbeat=False,
                )
                dec = RouteDecision(tier="xl", model="/local/path/model.gguf", wrap_up=False, reason="test")
                reply, reason = chat_fn([{"role": "user", "content": "hi"}], dec)

        self.assertEqual(reply, "remote ok")
        self.assertEqual(reason, "stop")
        srv_mgr.ensure_tier.assert_not_called()
        self.assertEqual(captured["url"], "https://api.nano-gpt.com/api/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer sk-nano-testsecret12345")
        self.assertEqual(captured["vpn"], "mullvad")
        body = captured["body"]
        assert isinstance(body, dict)
        self.assertNotIn("grammar", body)
        self.assertNotIn(".gguf", str(body.get("model")))

    def test_sanitize_settings_persists_online_keys(self) -> None:
        clean = sanitize_settings(
            {
                "online_mode": "hybrid",
                "hybrid_swarm": False,
                "require_vpn": "tor",
                "remote_provider": "nanogpt",
                "remote_lane": "tee",
                "remote_model": "TEE/llama3-3-70b",
                "remote_swarm_model": "TEE/qwen-2.5-7b-instruct",
            }
        )
        self.assertEqual(clean["online_mode"], "hybrid")
        self.assertFalse(clean["hybrid_swarm"])
        self.assertEqual(clean["require_vpn"], "tor")
        self.assertEqual(clean["remote_lane"], "tee")
        self.assertEqual(clean["remote_model"], "TEE/llama3-3-70b")
        self.assertEqual(clean["remote_swarm_model"], "TEE/qwen-2.5-7b-instruct")

    def test_hybrid_swarm_cheap_remote_soldiers_and_cli_controls(self) -> None:
        from engine.swarm import _SWARM_TLS, is_in_swarm_soldier

        # 1. resolve_remote_target respects offline airgap, hybrid_swarm toggle, and isolates swarm from xl override
        with mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-nano-swarmtest123"}, clear=False):
            self.assertIsNone(resolve_remote_target("caveman", online_mode="offline", is_swarm=True))
            self.assertIsNone(
                resolve_remote_target("caveman", online_mode="hybrid", is_swarm=True, hybrid_swarm=False)
            )
            t_cod = resolve_remote_target(
                "caveman",
                online_mode="hybrid",
                lane="coding",
                remote_model_override="deepseek/deepseek-reasoner",
                is_swarm=True,
                hybrid_swarm=True,
            )
            self.assertIsNotNone(t_cod)
            assert t_cod is not None
            self.assertEqual(t_cod.model_id, "deepseek/deepseek-chat")
            self.assertIn("hybrid:swarm->", t_cod.reason)

            t_tee = resolve_remote_target(
                "caveman",
                online_mode="hybrid",
                lane="tee",
                is_swarm=True,
                swarm_model_override="TEE/qwen-2.5-7b-instruct",
            )
            self.assertIsNotNone(t_tee)
            assert t_tee is not None
            self.assertEqual(t_tee.model_id, "TEE/qwen-2.5-7b-instruct")

        # 2. Inside soldier thread (`_SWARM_TLS.depth > 0`), caveman goes remote; outside soldier, caveman stays local
        srv_mgr = mock.MagicMock()
        srv_mgr.base_url = "http://127.0.0.1:8080"
        state = AgentState(cwd="/tmp")
        remote_models: list[str] = []

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def iter_lines(self):
                return iter(self._body.splitlines())

            def __iter__(self):
                return iter(self._body.splitlines(keepends=True))

        local_sse = b'data: {"choices":[{"delta":{"content":"local ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        sse = b'data: {"choices":[{"delta":{"content":"soldier ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

        def _fake_local(req, timeout=45.0):
            return _FakeResp(local_sse)

        def _fake_remote(req, *, timeout=45.0, require_vpn="off"):
            body = json.loads(req.data.decode("utf-8"))
            remote_models.append(str(body.get("model")))
            return _FakeResp(sse)

        chat_fn = make_chat_fn(
            state,
            srv_mgr,
            online_mode="hybrid",
            require_vpn="mullvad",
            remote_lane="coding",
            remote_model="deepseek/deepseek-reasoner",
            hybrid_swarm=True,
            remote_swarm_model="deepseek/deepseek-chat",
            suppress_stream=True,
            use_heartbeat=False,
        )
        cav_dec = RouteDecision(tier="caveman", model="mistral-5-nano", wrap_up=False, reason="test")
        with mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-nano-swarmtest123"}, clear=False):
            with (
                mock.patch("engine.chat_client.open_remote_request", side_effect=_fake_remote),
                mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_local),
            ):
                # Parent / Judge / normal step stays local ($0)
                self.assertFalse(is_in_swarm_soldier())
                r_local, _ = chat_fn([{"role": "user", "content": "hi"}], cav_dec)
                self.assertEqual(r_local, "local ok")
                srv_mgr.ensure_tier.assert_called_once()

                # Soldier thread automatically bursts remotely to cheap swarm model
                srv_mgr.ensure_tier.reset_mock()
                _SWARM_TLS.depth = 1
                try:
                    self.assertTrue(is_in_swarm_soldier())
                    r_sw, _ = chat_fn([{"role": "user", "content": "hi"}], cav_dec)
                finally:
                    _SWARM_TLS.depth = 0
                self.assertEqual(r_sw, "soldier ok")
                srv_mgr.ensure_tier.assert_not_called()
                self.assertEqual(remote_models, ["deepseek/deepseek-chat"])

        # 3. /swarm hybrid, /swarm model, and /swarm status work cleanly in ReplSession
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            with mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-nano-swarmtest123"}, clear=False):
                sess = ReplSession(
                    state=AgentState(cwd=tmp),
                    plan_path=root / "plan.json",
                    state_path=root / "state.md",
                    settings_path=root / "settings.json",
                    events_path=root / "events.jsonl",
                    heartbeat_path=root / "hb.json",
                    out=out,
                )
                try:
                    sess.online_mode = "hybrid"
                    sess.remote_lane = "coding"
                    self.assertTrue(sess.handle_line("/swarm model openai/gpt-oss-20b"))
                    self.assertEqual(sess.remote_swarm_model, "openai/gpt-oss-20b")
                    self.assertTrue(sess.handle_line("/swarm status"))
                    self.assertIn("mode=hybrid (soldiers->openai/gpt-oss-20b | judge=local)", out.getvalue())
                    self.assertTrue(sess.handle_line("/swarm hybrid off"))
                    self.assertFalse(sess.hybrid_swarm)
                    self.assertTrue(sess.handle_line("/swarm model auto"))
                    self.assertEqual(sess.remote_swarm_model, "")
                finally:
                    sess.shutdown()


class SwarmTelemetryAndUiTests(unittest.TestCase):
    def test_swarm_telemetry_tracks_per_agent_mean_tps(self) -> None:
        events: list[tuple[int, int, float]] = []
        tel = _SwarmTelemetry(2, on_status=lambda a, t, m: events.append((a, t, m)))
        tel.mark_start(1)
        tel.mark_start(2)
        tel.mark_tps(1, 40.0, 100, False)
        tel.mark_tps(2, 20.0, 100, False)
        m1 = tel.mark_done(1)
        m2 = tel.mark_done(2)
        self.assertEqual(m1, 40.0)
        self.assertEqual(m2, 20.0)
        mean_all, per_map = tel.summary_stats()
        self.assertEqual(mean_all, 30.0)
        self.assertEqual(per_map, {1: 40.0, 2: 20.0})
        self.assertEqual(events[-1], (0, 2, 30.0))

    def test_status_bars_replace_hourglass_and_show_swarm_counts(self) -> None:
        st_txt = build_status_text(
            AgentState(cwd="/tmp"),
            default_plan("goal", []),
            {"running": False},
            active_task="swarm 2/3 12s",
        ).plain
        self.assertNotIn("⏳", st_txt)
        self.assertIn("[*] swarm 2/3 12s", st_txt)

        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
            )
            try:
                sess.online_mode = "hybrid"
                sess._swarm_total = 3
                sess._swarm_active = 2
                sess._swarm_mean_tps = 36.4
                with mock.patch.object(sess.worker, "status_snapshot", return_value=("swarm", "", 14.0, 0)):
                    dock = sess.build_dock_status(120)
                self.assertNotIn("⏳", dock)
                self.assertIn("[*] swarm 2/3 14s", dock)
                self.assertIn("36.4t/s/ag", dock)
                self.assertIn(":hyb", dock)
            finally:
                sess.shutdown()

    def test_race_remote_concurrent_skips_local_vram_throttle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hello.py"
            p.write_text("x = 1\n", encoding="utf-8")
            state = AgentState(cwd=tmp)
            plan = default_plan("test", ["step 1"])
            srv = mock.MagicMock()

            def _fake_chat(_msgs, _dec):
                return "done", "stop"

            res, summary = race_best_of_n_step(
                state,
                plan,
                plan["steps"][0],
                chat_fn=_fake_chat,
                tool_fn=lambda _line, _s: "",
                server_manager=srv,
                n_candidates=2,
                remote_concurrent=True,
                use_officer_judge=False,
            )
            srv.allocate_for_workload.assert_not_called()
            self.assertEqual(summary.candidates_run, 2)
            self.assertIn(res.status, ("done", "checkpointed"))


class PathLinesAndVoiceTests(unittest.TestCase):
    def test_parse_path_and_lines_variants(self) -> None:
        self.assertEqual(parse_path_and_lines("@src/app.py#L10-L25"), ("src/app.py", 10, 25))
        self.assertEqual(parse_path_and_lines("src/app.py:5-12"), ("src/app.py", 5, 12))
        self.assertEqual(parse_path_and_lines("@src/app.py 3 8"), ("src/app.py", 3, 8))
        self.assertEqual(parse_path_and_lines("@assets/cat.png"), ("assets/cat.png", None, None))

    def test_preview_and_view_accept_at_file_and_line_slice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "demo.py"
            sample.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
            )
            try:
                handle_preview_cmd(sess, "@demo.py#L2-L3")
                txt_p = out.getvalue()
                self.assertIn("2│ line2", txt_p)
                self.assertIn("3│ line3", txt_p)
                self.assertNotIn("1│ line1", txt_p)

                out.truncate(0)
                out.seek(0)
                handle_view_cmd(sess, "@demo.py 3 4")
                txt_v = out.getvalue()
                self.assertIn("3│ line3", txt_v)
                self.assertIn("4│ line4", txt_v)
            finally:
                sess.shutdown()

    def test_async_term_set_prompt_buffer_and_voice_streaming(self) -> None:
        from engine.media_ops import _clean_transcript_text, _is_mostly_non_latin_boxes

        self.assertEqual(_clean_transcript_text("[BLANK_AUDIO] bonjour café\ufffd [NOISE]"), "bonjour café")
        self.assertTrue(_is_mostly_non_latin_boxes("안녕하세요"))
        self.assertFalse(_is_mostly_non_latin_boxes("bonjour café"))

        term = AsyncTerminal(keymap="vim")
        term.vim_state = "normal"
        term._browsing_buffer = True
        term.set_prompt_buffer("hello\ufffd streaming voice\x07", enter_insert=True)
        self.assertEqual(term.current_buffer, "hello streaming voice")
        self.assertEqual(term.vim_state, "insert")
        self.assertFalse(term._browsing_buffer)
        self.assertEqual(term.cursor_pos, len("hello streaming voice"))

        out = io.StringIO()
        sess = ReplSession(
            state=AgentState(cwd="/tmp"),
            plan_path=Path("/tmp") / "plan_v_test.json",
            state_path=Path("/tmp") / "state_v_test.md",
            out=out,
            async_term=term,
        )
        try:
            def _fake_listen(**kwargs):
                cb = kwargs.get("on_partial")
                if cb:
                    cb("hello")
                    self.assertEqual(term.current_buffer, "hello")
                return True, "hello edited prompt"

            with (
                mock.patch("engine.media_ops.native_listen", side_effect=_fake_listen),
                mock.patch("engine.media_ops._termux_stt_available", return_value=(True, "")),
            ):
                ret = handle_voice_cmd(sess, "5")
            self.assertIsNone(ret)
            self.assertEqual(term.current_buffer, "hello edited prompt")
            self.assertIn("ready in prompt", "\n".join(term.scrollback_lines))
        finally:
            sess.shutdown()

    def test_whisper_cli_flags_and_lib_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_lib = Path(tmp) / "libggml.so.1"
            fake_lib.write_text("", encoding="utf-8")
            with mock.patch.dict("os.environ", {"GIN_WHISPER_LIB_DIR": tmp, "GIN_WHISPER_LANG": "auto"}):
                env = _whisper_env()
                self.assertIn(tmp, env.get("LD_LIBRARY_PATH", ""))

            wav = Path(tmp) / "in.wav"
            wav.write_bytes(b"RIFF")
            cp = subprocess.CompletedProcess(["whisper-cli"], 0, stdout="bonjour world\n", stderr="")
            with mock.patch("subprocess.run", return_value=cp) as m_run:
                ok, text = _transcribe_wav_file("/usr/bin/whisper-cli", "/tmp/m.bin", wav)
            self.assertTrue(ok)
            self.assertEqual(text, "bonjour world")
            argv = m_run.call_args.args[0]
            self.assertIn("--no-prints", argv)
            self.assertIn("-l", argv)
            self.assertIn("auto", argv)

    def test_privacy_wizard_imports_cleanly(self) -> None:
        import scripts.privacy_wizard as pw

        self.assertTrue(callable(pw.main))
        self.assertTrue(callable(pw.upsert_env_text))

    def test_remote_model_autocomplete_and_budget_sizing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "cache.json"
            save_cached_remote_models([{"id": "TEE/custom-qwen-72b"}], cache_path=cp)
            known = list_known_remote_models(cache_path=cp)
            self.assertIn("TEE/custom-qwen-72b", known)
            self.assertIn("TEE/llama3-3-70b", known)

        self.assertEqual(parse_balance_usd({"usd_balance": "4.92"}), 4.92)
        self.assertEqual(recommend_remote_swarm_workers(0.15, pending_steps=6, max_wave_width=6)[0], 1)
        self.assertEqual(recommend_remote_swarm_workers(15.0, pending_steps=6, max_wave_width=6)[0], 6)
        self.assertEqual(recommend_remote_swarm_workers(15.0, pending_steps=2, max_wave_width=2)[0], 2)

        cands_online = complete_slash_line("/online model tee")
        self.assertTrue(any(c.startswith("TEE/") for c in cands_online))
        cands_model = complete_slash_line("/model deepseek")
        self.assertTrue(any("deepseek" in c for c in cands_model))
        cands_settings = complete_slash_line("/settings remote_model llama")
        self.assertTrue(any("llama" in c.lower() for c in cands_settings))

    def test_online_mode_hud_hides_gpu_and_shows_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp, prefer_device="gpu"),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
            )
            try:
                sess.online_mode = "online"
                sess.remote_lane = "tee"
                sess.require_vpn = "mullvad"
                sess._remote_balance_usd = 4.85
                sess._last_route_is_remote = True
                sess._last_route_model = "TEE/llama3-3-70b"
                hdr = sess.build_header_status(120)
                dock = sess.build_dock_status(120)
                self.assertNotIn("gpu", hdr.lower())
                self.assertNotIn("gpu", dock.lower())
                self.assertIn("$4.85", hdr)
                self.assertIn("$4.85", dock)
                self.assertIn("net:", hdr)
            finally:
                sess.shutdown()

    def test_async_term_preserves_image_previews_in_replay(self) -> None:
        term = AsyncTerminal(out_stream=io.StringIO())
        term.write_raw_above_prompt("\x1b[38;2;255;0;0m▀\x1b[0m\n")
        term.write_raw_above_prompt("\x1b_Ga=T,f=100;AAAA\x1b\\\n")
        with term._io_lock:
            replayed = term._render_replay_lines_locked(80)
        joined = "\n".join(replayed)
        self.assertIn("\x1b[38;2;255;0;0m▀", joined)
        self.assertIn("\x1b_Ga=T,f=100;AAAA\x1b\\", joined)

    def test_kitty_unicode_placeholder_locks_scroll_and_reuploads_after_ed2(self) -> None:
        import struct
        import zlib
        from ui.async_term import _clip_ansi_text
        from ui.img_preview import render_image_preview

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "shot.png"
            ihdr = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
            scan = b"".join(b"\x00" + (b"\x40\x80\xc0" * 8) for _ in range(8))
            png.write_bytes(
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(scan))
                + _chunk(b"IEND", b"")
            )
            payload, proto, is_raw = render_image_preview(png, mode="kitty", max_cols=12, max_rows=6)
            self.assertEqual(proto, "kitty")
            self.assertTrue(is_raw)
            self.assertIn("\x1b_Ga=T,f=100,U=1,C=1,q=2,", payload)
            self.assertNotRegex(payload, r"\x1b\[\d+A")

            # JPEG bytes (even misnamed as .png) must coerce to PNG + U=1,C=1 placeholders even if venv lacks PIL
            from PIL import Image
            jpg_png = Path(tmp) / "fake_png_is_jpeg.png"
            Image.new("RGB", (24, 24), (200, 120, 60)).save(jpg_png, format="JPEG")
            jp_payload, jp_proto, jp_raw = render_image_preview(jpg_png, mode="kitty", max_cols=12, max_rows=6)
            self.assertEqual(jp_proto, "kitty")
            self.assertTrue(jp_raw)
            self.assertIn("\x1b_Ga=T,f=100,U=1,C=1,q=2,", jp_payload)
            self.assertIn("\U0010EEEE", jp_payload)

            import sys
            with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
                ff_payload, ff_proto, ff_raw = render_image_preview(jpg_png, mode="kitty", max_cols=12, max_rows=6)
            self.assertEqual(ff_proto, "kitty")
            self.assertTrue(ff_raw)
            self.assertIn("\x1b_Ga=T,f=100,U=1,C=1,q=2,", ff_payload)

            # Without PIL, unknown/non-PNG formats must never run chafa --format=kitty
            bad_img = Path(tmp) / "raw.webp"
            bad_img.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
            with mock.patch("ui.img_preview._coerce_to_png_bytes", return_value=None):
                with mock.patch("ui.img_preview._run_chafa", return_value="▀▀") as chafa_mock:
                    fb_pay, fb_proto, fb_raw = render_image_preview(bad_img, mode="kitty", max_cols=12, max_rows=6)
            self.assertEqual(fb_proto, "blocks")
            self.assertFalse(fb_raw)
            self.assertEqual(fb_pay, "▀▀")
            chafa_mock.assert_called_once()
            self.assertEqual(chafa_mock.call_args.args[1], "symbols")

            # Combining diacritics stay attached and do not count as extra columns in _clip_ansi_text
            first_grid = payload.split("\x1b\\", 1)[1].splitlines()[0]
            clipped = _clip_ansi_text(first_grid, 10)
            self.assertEqual(clipped.count("\U0010EEEE"), 8)

            out = io.StringIO()
            term = AsyncTerminal(out_stream=out)
            term._active = True
            term._dock_active = True
            term._cols = 80
            term._rows = 24
            term._feed_top = 2
            term._feed_bottom = 21

            term.write_raw_above_prompt(payload)
            self.assertEqual(len(term._gfx_uploads), 1)
            self.assertEqual(len(term._gfx_live_ids), 1)
            img_rows = payload.split("\x1b\\", 1)[1].splitlines()
            self.assertEqual(len(term._feed_lines), len(img_rows))
            # While docked live write happened without cursor-up jumping
            written = out.getvalue()
            self.assertIn("\x1b8", written)
            self.assertNotRegex(written, r"\x1b\[\d+A")

            # Simulate resize / ED2 clearing live IDs, then entering Vim Scroll Mode
            out.truncate(0)
            out.seek(0)
            with term._io_lock:
                term._gfx_live_ids.clear()
                term._browsing_buffer = True
                term.vim_state = "scroll"
                term._scroll_top = 0
                term._sel_cur_line = 0
                term._render_viewer_locked()
                self.assertEqual(len(term._gfx_live_ids), 1)
            viewer_out = out.getvalue()
            self.assertIn("U=1,C=1,q=2,i=", viewer_out)
            self.assertIn("\U0010EEEE", viewer_out)
            # Active cursor row over an image must not force underline SGR onto image cells
            self.assertNotIn("\x1b[4m", viewer_out)

    def test_unknown_slash_typo_does_not_call_llm_and_hw_suggest(self) -> None:
        from engine.hardware import recommend_models_for_hardware, VramInfo

        lines = recommend_models_for_hardware(
            need="tee",
            vram_info=VramInfo(
                total_bytes=16 * 1024**3,
                used_bytes=2 * 1024**3,
                free_bytes=14 * 1024**3,
                source="drm:card1",
            ),
            ram_bytes=62 * 1024**3,
            physical_cores=8,
        )
        joined = "\n".join(lines)
        self.assertIn("14.0/16.0 GiB", joined)
        self.assertIn("TEE/llama3-3-70b", joined)

        # Verify Vim visual `y` and normal `yy` forward yanked text to OS clipboard helper.
        term = AsyncTerminal(out_stream=io.StringIO())
        term._view_lines = ["alpha line", "beta line"]
        term._view_source = "demo"
        term._browsing_buffer = True
        term.edit_mode = "vim"
        term.vim_state = "visual_line"
        term._sel_anchor_line = 0
        term._sel_cur_line = 1
        with mock.patch("ui.async_term._copy_to_system_clipboard", return_value=True) as m_clip:
            term._handle_vim_normal_char("y", [])
            self.assertEqual(term._kill_buf, "alpha line\nbeta line")
            m_clip.assert_called_once()
            term.vim_state = "normal"
            term._sel_cur_line = 1
            term._handle_vim_normal_char("y", [])
            term._handle_vim_normal_char("y", [])
            self.assertEqual(term._kill_buf, "beta line")
            self.assertEqual(m_clip.call_count, 2)

    def test_global_setup_flags_and_in_chat_online_key_and_voice_setup(self) -> None:
        from cli import _build_arg_parser
        from engine.cli_commands import handle_online_cmd

        parser = _build_arg_parser()
        ns = parser.parse_args(["--setup-online"])
        self.assertTrue(ns.setup_online)
        ns_w = parser.parse_args(["--setup-whisper"])
        self.assertTrue(ns_w.setup_whisper)

        with tempfile.TemporaryDirectory() as tmp:
            fake_env = Path(tmp) / ".env"
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
            )
            try:
                with mock.patch("core.state.BASE_DIR", Path(tmp)):
                    with mock.patch.dict("os.environ", {}, clear=False):
                        handle_online_cmd(sess, "key sk-nano-unit-test-key-123456")
                        self.assertIn("sk-nano-unit-test-key-123456", fake_env.read_text(encoding="utf-8"))
                with mock.patch("scripts.privacy_wizard.main", return_value=0) as m_pw:
                    handle_voice_cmd(sess, "setup")
                m_pw.assert_called_once_with(["--whisper"])
            finally:
                sess.shutdown()

    def test_auto_model_profile_selection_across_hardware(self) -> None:
        from engine.hardware import VramInfo, select_auto_model_profile

        p_high = select_auto_model_profile("coding", vram_info=VramInfo(24 * 1024**3, 1 * 1024**3, 23 * 1024**3), ram_bytes=64 * 1024**3, physical_cores=16)
        self.assertEqual(p_high.tier_class, "high_vram")
        self.assertIn("32B", p_high.repo_id)

        v16 = VramInfo(16 * 1024**3, 1 * 1024**3, 15 * 1024**3)
        p_mid = select_auto_model_profile("uncensored", vram_info=v16, ram_bytes=32 * 1024**3, physical_cores=8)
        self.assertEqual(p_mid.tier_class, "mid_vram")
        self.assertIn("Swift-Qwen4-35B-A3B", p_mid.repo_id)
        self.assertEqual(p_mid.prefer_device, "balanced")
        p_mid_cod = select_auto_model_profile("coding", vram_info=v16, ram_bytes=32 * 1024**3, physical_cores=8)
        self.assertEqual(p_mid_cod.tier_class, "mid_vram")
        self.assertIn("30B-A3B", p_mid_cod.repo_id)
        self.assertEqual(p_mid_cod.prefer_device, "balanced")
        p_mid_low_ram = select_auto_model_profile("uncensored", vram_info=v16, ram_bytes=16 * 1024**3, physical_cores=8)
        self.assertEqual(p_mid_low_ram.tier_class, "mid_vram")
        self.assertIn("abliterated", p_mid_low_ram.repo_id)
        self.assertEqual(p_mid_low_ram.prefer_device, "gpu")
        p_mid_cod_low = select_auto_model_profile("coding", vram_info=v16, ram_bytes=16 * 1024**3, physical_cores=8)
        self.assertEqual(p_mid_cod_low.tier_class, "mid_vram")
        self.assertIn("14B", p_mid_cod_low.repo_id)
        self.assertEqual(p_mid_cod_low.prefer_device, "gpu")
        from engine.hardware import VramInfo as _VramInfo
        v16_b = _VramInfo(16 * 1024**3, 1 * 1024**3, 15 * 1024**3)
        v24_b = _VramInfo(24 * 1024**3, 0, 24 * 1024**3)
        p_hi_unc = select_auto_model_profile(
            "uncensored", vram_info=v24_b, ram_bytes=32 * 1024**3, physical_cores=8
        )
        self.assertEqual(p_hi_unc.tier_class, "high_vram")
        self.assertEqual(p_hi_unc.remote_lane, "uncensored")
        for _tn in ("tee", "private"):
            p_tee_lane = select_auto_model_profile(
                _tn, vram_info=v16_b, ram_bytes=32 * 1024**3, physical_cores=8
            )
            self.assertEqual(p_tee_lane.need, "coding")
            self.assertEqual(p_tee_lane.remote_lane, "tee")
        p_mid_26_unc = select_auto_model_profile(
            "uncensored", vram_info=v16_b, ram_bytes=26 * 1024**3, physical_cores=8
        )
        self.assertEqual(p_mid_26_unc.tier_class, "mid_vram")
        self.assertIn("abliterated", p_mid_26_unc.repo_id.lower())
        self.assertEqual(p_mid_26_unc.prefer_device, "gpu")
        p_mid_26_cod = select_auto_model_profile(
            "coding", vram_info=v16_b, ram_bytes=26 * 1024**3, physical_cores=8
        )
        self.assertEqual(p_mid_26_cod.tier_class, "mid_vram")
        self.assertIn("30B-A3B", p_mid_26_cod.repo_id)
        self.assertEqual(p_mid_26_cod.prefer_device, "balanced")

        p_cpu = select_auto_model_profile("coding", vram_info=None, ram_bytes=16 * 1024**3, physical_cores=8)
        self.assertEqual(p_cpu.tier_class, "cpu_ram")
        self.assertEqual(p_cpu.prefer_device, "cpu-only")

        p_high_cpu = select_auto_model_profile("coding", vram_info=None, ram_bytes=64 * 1024**3, physical_cores=4)
        self.assertEqual(p_high_cpu.tier_class, "high_ram_cpu")
        self.assertIn("30B-A3B", p_high_cpu.repo_id)

        # 6 GiB lands in cpu_ram (phones/Termux get 4B models)
        p_tiny = select_auto_model_profile("coding", vram_info=None, ram_bytes=6 * 1024**3, physical_cores=4)
        self.assertEqual(p_tiny.tier_class, "cpu_ram")
        self.assertIn("Qwen3-4B", p_tiny.repo_id)

        p_phone = select_auto_model_profile("uncensored", vram_info=None, ram_bytes=6 * 1024**3, physical_cores=8)
        self.assertEqual(p_phone.tier_class, "cpu_ram")
        self.assertIn("Qwen3-4B-abliterated", p_phone.repo_id)

        p_micro = select_auto_model_profile("coding", vram_info=None, ram_bytes=4 * 1024**3, physical_cores=4)
        self.assertEqual(p_micro.tier_class, "lightweight")
        self.assertIn("1.5B", p_micro.repo_id)

    def test_patch_f_model_setup_tor_fail_closed_and_shlex_cmd(self) -> None:
        from engine.hardware import AutoModelProfile
        from scripts.model_setup import (
            build_env_updates_for_model,
            download_hf_files,
            resolve_hf_gguf_files,
        )

        # 1. resolve_hf_gguf_files fails closed when Tor is down
        with mock.patch("scripts.model_setup.verify_vpn_guard", return_value=(False, "tor down")):
            with self.assertRaises(RuntimeError) as ctx:
                resolve_hf_gguf_files("org/model-gguf", require_vpn="tor")
            self.assertIn("vpn-guard", str(ctx.exception))

        # 2. download_hf_files passes --proxy socks5h:// and refuses clearnet fallback on curl failure
        with tempfile.TemporaryDirectory() as tmp:
            seen_cmds: list[list[str]] = []

            def _fail_curl(cmd, check=False):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 7)

            with mock.patch("scripts.model_setup.verify_vpn_guard", return_value=(True, "tor ok")),                  mock.patch("shutil.which", return_value="/usr/bin/curl"),                  mock.patch("subprocess.run", side_effect=_fail_curl),                  mock.patch("urllib.request.urlopen") as m_open:
                with self.assertRaises(RuntimeError) as ctx_d:
                    download_hf_files("org/model-gguf", ["model-Q4_K_M.gguf"], Path(tmp), require_vpn="tor", log_fn=lambda *_: None)
                self.assertIn("refusing clearnet fallback", str(ctx_d.exception))
                m_open.assert_not_called()
                self.assertTrue(any("--proxy" in c and "socks5h://127.0.0.1:9050" in c for c in seen_cmds))

            # 3. build_env_updates_for_model quotes paths containing spaces via shlex.join
            spaced = Path(tmp) / "my models" / "qwen 4b.gguf"
            spaced.parent.mkdir(parents=True, exist_ok=True)
            spaced.write_bytes(b"GGUF" + b"\x00" * 64)
            prof = AutoModelProfile("cpu_ram", "uncensored", "org/m", ("Q4_K_M",), 16384, "cpu-only", 2.6, "uncensored", "test")
            with mock.patch("scripts.model_setup._find_binary", return_value=Path("/usr/bin/llama-server")),                  mock.patch("scripts.model_setup.compute_n_cpu_moe", return_value=(None, "")):
                upd = build_env_updates_for_model(spaced, prof)
            self.assertIn(f"'{spaced}'", upd["GIN_LLM_CMD"])

    def test_patch_f_privacy_wizard_pip_and_hunyuan3d_tor_guards(self) -> None:
        from scripts.hunyuan3d_cli import _apply_hf_privacy_guard
        from scripts.privacy_wizard import _ensure_python_whisper_fallback

        # 1. privacy_wizard refuses clearnet pip install when Tor is down
        with mock.patch("scripts.privacy_wizard._preflight_whisper_backend", return_value=(False, "missing")),              mock.patch("scripts.privacy_wizard.verify_vpn_guard", return_value=(False, "tor down")),              mock.patch("subprocess.run") as m_pip:
            ok, msg = _ensure_python_whisper_fallback(None, "/tmp/ggml-base.bin", require_vpn="tor")
            self.assertFalse(ok)
            self.assertIn("blocked", msg)
            m_pip.assert_not_called()

        # 2. hunyuan3d forces HF_HUB_OFFLINE=1 & telemetry off when Tor guard fails
        with mock.patch.dict("os.environ", {"GIN_REQUIRE_VPN": "tor"}, clear=False),              mock.patch("engine.remote.verify_vpn_guard", return_value=(False, "tor down")):
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            offline = _apply_hf_privacy_guard()
            self.assertTrue(offline)
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")

    def test_patch_f_piper_dir_alignment_and_remote_lane_dedup(self) -> None:
        from engine.hardware import VramInfo, recommend_models_for_hardware
        from engine.media_ops import _select_voice_model
        from engine.remote import DEFAULT_LANE_MODELS

        with tempfile.TemporaryDirectory() as tmp:
            alt_dir = Path(tmp) / "piper"
            alt_dir.mkdir(parents=True)
            en_voice = alt_dir / "en_US-lessac-medium.onnx"
            en_voice.write_bytes(b"onnx")
            with mock.patch("engine.media_ops.FR_MODEL", Path(tmp) / "missing_fr.onnx"),                  mock.patch("engine.media_ops.EN_MODEL", Path(tmp) / "missing_en.onnx"),                  mock.patch("engine.media_ops.PIPER_VOICE_DIRS", (Path(tmp) / "piper-voices", alt_dir)),                  mock.patch.dict("os.environ", {"GIN_PIPER_MODEL": ""}, clear=False):
                m_path, tag = _select_voice_model("hello world")
                self.assertEqual(m_path, str(en_voice))
                self.assertEqual(tag, "en")

        rec_unc = "\n".join(recommend_models_for_hardware(need="uncensored", vram_info=VramInfo(16 * 1024**3, 1 * 1024**3, 15 * 1024**3)))
        self.assertIn(DEFAULT_LANE_MODELS["uncensored"]["xs"], rec_unc)
        self.assertIn(DEFAULT_LANE_MODELS["uncensored"]["xl"], rec_unc)

    def test_model_setup_resolves_quant_and_writes_env(self) -> None:
        from engine.hardware import VramInfo
        from scripts.model_setup import _match_quant_group, run_auto_model_setup

        # Single + multi-shard GGUF matching
        self.assertEqual(
            _match_quant_group(["foo-Q8_0.gguf", "foo-Q4_K_M.gguf"], ("Q4_K_M",)),
            ["foo-Q4_K_M.gguf"],
        )
        self.assertEqual(
            _match_quant_group(
                ["m-IQ4_XS-00002-of-00002.gguf", "m-IQ4_XS-00001-of-00002.gguf", "m-Q8_0.gguf"],
                ("Q4_K_M", "IQ4_XS"),
            ),
            ["m-IQ4_XS-00001-of-00002.gguf", "m-IQ4_XS-00002-of-00002.gguf"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_p = root / ".env"
            models_d = root / "models"
            fake_gguf = models_d / "Qwen3-14B-Q4_K_M.gguf"

            class _FakeResp:
                def __init__(self, data: bytes) -> None:
                    self._data = data
                    self._done = False

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def read(self, n: int = -1) -> bytes:
                    if self._done:
                        return b""
                    self._done = True
                    return self._data

            fake_meta = json.dumps({"siblings": [{"rfilename": "Qwen3-14B-Q4_K_M.gguf"}]}).encode("utf-8")
            fake_gguf_bytes = b"GGUF" + b"\x00" * (1024 * 1024 + 16)

            def _fake_urlopen(req, timeout=15.0):
                u = req.full_url if hasattr(req, "full_url") else str(req)
                return _FakeResp(fake_meta if "/api/models/" in u else fake_gguf_bytes)

            with mock.patch("engine.hardware.detect_vram", return_value=VramInfo(16 * 1024**3, 1 * 1024**3, 15 * 1024**3)), \
                 mock.patch("engine.hardware.detect_available_ram_bytes", return_value=16 * 1024**3):
                with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                    with mock.patch("shutil.which", side_effect=lambda n: None):
                        ok, msg = run_auto_model_setup(
                            need="coding",
                            env_path=env_p,
                            models_dir=models_d,
                            log_fn=lambda _s: None,
                        )
            self.assertTrue(ok, msg)
            self.assertTrue(fake_gguf.is_file())
            env_txt = env_p.read_text(encoding="utf-8")
            self.assertIn("Qwen3-14B-Q4_K_M.gguf", env_txt)
            self.assertIn("GIN_COMPUTE_MODE=gpu", env_txt)

    def test_setup_models_cli_flag_parses(self) -> None:
        from cli import _build_arg_parser

        ns = _build_arg_parser().parse_args(["--setup-models", "uncensored"])
        self.assertEqual(ns.setup_models, "uncensored")
        ns_def = _build_arg_parser().parse_args(["--setup-models"])
        self.assertEqual(ns_def.setup_models, "coding")

        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            called: list[int] = []
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
                chat_fn=lambda _m, _d: (called.append(1) or ("nope", "stop")),
            )
            try:
                sess.handle_line("/quti")
                self.assertEqual(called, [])
                self.assertIn("did you mean /quit", out.getvalue())
            finally:
                sess.shutdown()

    def test_soft_nighttime_vad_and_voice_mic_selection(self) -> None:
        from array import array
        from engine.media_ops import _preflight_whisper_backend, _record_raw_pcm_vad, list_audio_sources, set_default_audio_source

        # Ambient RMS=66 (quiet mic), soft speech RMS=125 (< old 2.4x=158, > new 1.45*66+16=111.7)
        amb = array("h", [66 if i % 2 == 0 else -66 for i in range(1600)]).tobytes()
        soft = array("h", [125 if i % 2 == 0 else -125 for i in range(1600)]).tobytes()
        stream = io.BytesIO((b"\x00\x00" * 1600) + (amb * 3) + (soft * 5) + (amb * 12))
        fake_proc = mock.MagicMock()
        fake_proc.stdout = stream
        fake_proc.stderr = io.BytesIO(b"")
        fake_proc.poll.return_value = 0

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "soft.wav"
            with mock.patch("engine.media_ops.subprocess.Popen", return_value=fake_proc):
                ok, err = _record_raw_pcm_vad("/usr/bin/parecord", wav_p, silence_seconds=0.8)
            self.assertTrue(ok, err)

        pactl_out = (
            "Source #52\n"
            "\tName: alsa_input.usb-Cam.analog-stereo\n"
            "\tDescription: Webcam Analog Stereo\n"
            "\tMute: no\n"
            "\tVolume: front-left: 14%\n"
            "Source #235\n"
            "\tName: alsa_input.usb-Elgato_Wave3.mono\n"
            "\tDescription: Elgato Wave 3 Mono\n"
            "\tMute: no\n"
            "\tVolume: mono: 78%\n"
        )

        def _fake_run(argv, **kwargs):
            if "get-default-source" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="alsa_input.usb-Cam.analog-stereo\n", stderr="")
            if "list" in argv and "sources" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout=pactl_out, stderr="")
            if "set-default-source" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            if "--help" in argv:
                return subprocess.CompletedProcess(argv, 127, stdout="", stderr="error while loading shared libraries: libggml.so.1")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with mock.patch("shutil.which", return_value="/usr/bin/pactl"):
            with mock.patch("subprocess.run", side_effect=_fake_run):
                from engine.cmd_registry import complete_slash_line

                cur, srcs = list_audio_sources()
                self.assertEqual(cur, "alsa_input.usb-Cam.analog-stereo")
                self.assertEqual(len(srcs), 2)
                cands_all = complete_slash_line("/voice mic ")
                self.assertIn("alsa_input.usb-Elgato_Wave3.mono", cands_all)
                cands_elg = complete_slash_line("/voice mic elg")
                self.assertEqual(cands_elg, ["alsa_input.usb-Elgato_Wave3.mono"])
                ok_s, msg_s = set_default_audio_source("elgato")
                self.assertTrue(ok_s, msg_s)
                self.assertIn("Elgato Wave 3 Mono", msg_s)

        with mock.patch("subprocess.run", side_effect=_fake_run):
            with mock.patch("engine.media_ops._can_import_python_whisper", return_value=""):
                ok_pre, msg_pre = _preflight_whisper_backend("/usr/bin/whisper-cli", "/tmp/m.bin")
                self.assertFalse(ok_pre)
                self.assertIn("libggml.so.1", msg_pre)

    def test_remote_see_and_remote_gen_img_vpn_guarded(self) -> None:
        import base64
        from engine.asset_ops import native_gen_img
        from engine.media_ops import native_see

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                return self._body

        with tempfile.TemporaryDirectory() as tmp:
            img_in = Path(tmp) / "shot.png"
            png_stub = b"\x89PNG\r\n\x1a\n" + b"\x00" * 128
            img_in.write_bytes(png_stub)

            vis_payload = json.dumps({"choices": [{"message": {"content": "a red button on dark UI"}}]}).encode("utf-8")
            img_b64 = base64.b64encode(png_stub).decode("ascii")
            gen_payload = json.dumps({"data": [{"b64_json": img_b64}]}).encode("utf-8")

            def _fake_open(req, timeout=45.0, require_vpn="off"):
                self.assertEqual(require_vpn, "mullvad")
                u = req.full_url if hasattr(req, "full_url") else str(req)
                if "/images/generations" in u:
                    return _FakeResp(gen_payload)
                return _FakeResp(vis_payload)

            _base = {k: v for k, v in os.environ.items() if k not in ("GIN_IMG_CMD", "GIN_SD_CMD", "GIN_COMFY_URL")}
            _base["GIN_REMOTE_API_KEY"] = "sk-nano-test"
            with mock.patch.dict("os.environ", _base):
                with mock.patch("engine.remote.open_remote_request", side_effect=_fake_open):
                    txt = native_see(
                        f"{img_in} describe this",
                        cwd=tmp,
                        online_mode="online",
                        require_vpn="mullvad",
                    )
                    self.assertIn("red button", txt)

                    out_img = Path(tmp) / "out.png"
                    res = native_gen_img(
                        f"cyberpunk cat | {out_img}",
                        cwd=tmp,
                        online_mode="hybrid",
                        require_vpn="mullvad",
                    )
                    self.assertIn("[img] generated", res)
                    self.assertIn("remote:", res)
                    self.assertTrue(out_img.is_file())


class VaultE2EESyncTests(unittest.TestCase):
    def test_vault_crypto_seal_unlock_and_tamper_rejection(self) -> None:
        from engine.memory_ops import native_recall, native_remember
        from engine.vault import (
            decrypt_vault_bytes,
            encrypt_vault_bytes,
            seal_local_vault,
            unlock_local_vault,
        )

        blob = encrypt_vault_bytes(b'{"hello": "zero-knowledge"}', "correct-horse-battery")
        self.assertEqual(decrypt_vault_bytes(blob, "correct-horse-battery"), b'{"hello": "zero-knowledge"}')
        with self.assertRaises(ValueError):
            decrypt_vault_bytes(blob, "wrong-passphrase")
        tampered = blob[:-1] + bytes([blob[-1] ^ 0xFF])
        with self.assertRaises(ValueError):
            decrypt_vault_bytes(tampered, "correct-horse-battery")

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            db_p = data_dir / "memory.db"
            notes_d = data_dir / "notes"
            notes_d.mkdir(parents=True, exist_ok=True)
            (notes_d / "travel.md").write_text("T480 travel checklist\n", encoding="utf-8")
            native_remember("fact | hardware | main travel laptop has 64GB RAM", db_path=db_p)

            vault_p = seal_local_vault("my-strong-pw", data_dir=data_dir, wipe_plaintext=True)
            self.assertTrue(vault_p.is_file())
            self.assertFalse(db_p.is_file())
            self.assertFalse((notes_d / "travel.md").is_file())

            stats = unlock_local_vault("my-strong-pw", data_dir=data_dir, merge_existing=True)
            self.assertGreaterEqual(stats["memories_added"], 1)
            self.assertTrue(db_p.is_file())
            self.assertIn("T480", (notes_d / "travel.md").read_text(encoding="utf-8"))
            self.assertIn("64GB RAM", native_recall("travel laptop", db_path=db_p))

    def test_vault_additive_merge_and_git_sync(self) -> None:
        from engine.memory_ops import native_recall, native_remember
        from engine.vault import seal_local_vault, sync_remote_vault

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare_repo = root / "remote.git"
            subprocess.run(["git", "init", "--bare", str(bare_repo)], check=True, capture_output=True)

            # Machine A (Desktop) pushes initial memories + session + note
            d_desk = root / "desktop_data"
            (d_desk / "sessions").mkdir(parents=True, exist_ok=True)
            (d_desk / "notes").mkdir(parents=True, exist_ok=True)
            native_remember("fact | desktop | desktop has RX 9070 XT GPU", db_path=d_desk / "memory.db")
            (d_desk / "notes" / "todo.md").write_text("Desktop line\n", encoding="utf-8")
            (d_desk / "sessions" / "20261220-0001.json").write_text(
                json.dumps({"id": "s1", "updated_at": "2026-12-20T01:00:00", "messages": [{"role": "user", "content": "hi"}]}),
                encoding="utf-8",
            )
            ok_a, msg_a = sync_remote_vault(f"git:{bare_repo}", "shared-passphrase", data_dir=d_desk, require_vpn="off")
            self.assertTrue(ok_a, msg_a)

            # Machine B (T480) adds offline memories + divergent todo/session, then syncs additively!
            d_t480 = root / "t480_data"
            (d_t480 / "sessions").mkdir(parents=True, exist_ok=True)
            (d_t480 / "notes").mkdir(parents=True, exist_ok=True)
            native_remember("fact | travel | t480 offline train note", db_path=d_t480 / "memory.db")
            (d_t480 / "notes" / "todo.md").write_text("T480 offline edit\n", encoding="utf-8")
            (d_t480 / "sessions" / "20261220-0001.json").write_text(
                json.dumps(
                    {
                        "id": "s1",
                        "updated_at": "2026-12-20T02:00:00",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                    }
                ),
                encoding="utf-8",
            )
            ok_b, msg_b = sync_remote_vault(f"git:{bare_repo}", "shared-passphrase", data_dir=d_t480, require_vpn="off")
            self.assertTrue(ok_b, msg_b)

            # Both machines' memories exist cleanly, plus divergent note/session conflict copy preserved!
            rec = native_recall("RX 9070 XT", db_path=d_t480 / "memory.db")
            self.assertIn("9070 XT", rec)
            self.assertIn("train note", native_recall("offline train", db_path=d_t480 / "memory.db"))
            conflict_notes = list((d_t480 / "notes").glob("todo.conflict-*.md"))
            self.assertEqual(len(conflict_notes), 1)
            conflict_sess = list((d_t480 / "sessions").glob("20261220-0001.conflict-*.json"))
            self.assertEqual(len(conflict_sess), 1)
            self.assertTrue(any((d_t480 / "backups").glob("pre_sync_*.json.gz")))

            # Wrong passphrase refuses without clobbering local files
            ok_bad, msg_bad = sync_remote_vault(f"git:{bare_repo}", "wrong-pw", data_dir=d_t480, require_vpn="off")
            self.assertFalse(ok_bad)
            self.assertIn("decrypt failed", msg_bad)
            self.assertTrue((d_t480 / "memory.db").is_file())

            # Concurrent diverged Git push (Machine A pushes behind Machine B's clone -> Machine B syncs without rebase conflict!)
            native_remember("fact | sync | machine A concurrent fact", db_path=d_desk / "memory.db")
            ok_a2, msg_a2 = sync_remote_vault(f"git:{bare_repo}", "shared-passphrase", data_dir=d_desk, require_vpn="off")
            self.assertTrue(ok_a2, msg_a2)
            native_remember("fact | sync | machine B concurrent fact", db_path=d_t480 / "memory.db")
            ok_b2, msg_b2 = sync_remote_vault(f"git:{bare_repo}", "shared-passphrase", data_dir=d_t480, require_vpn="off")
            self.assertTrue(ok_b2, msg_b2)
            self.assertIn("machine A concurrent", native_recall("concurrent fact", db_path=d_t480 / "memory.db"))
            self.assertIn("machine B concurrent", native_recall("concurrent fact", db_path=d_t480 / "memory.db"))

            # Sealing when memory.db is absent/locked preserves existing sealed memories & refuses wrong passphrase
            (d_t480 / "memory.db").unlink(missing_ok=True)
            with self.assertRaises(ValueError):
                seal_local_vault("wrong-pw", data_dir=d_t480)
            seal_local_vault("shared-passphrase", data_dir=d_t480, wipe_plaintext=False)
            from engine.vault import unlock_local_vault
            unlock_local_vault("shared-passphrase", data_dir=d_t480, merge_existing=True)
            self.assertIn("machine A concurrent", native_recall("concurrent fact", db_path=d_t480 / "memory.db"))

    def test_vault_settings_and_slash_commands(self) -> None:
        from core.settings import load_settings, save_settings

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            set_p = root / "settings.json"
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=str(root)),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                settings_path=set_p,
                persist_settings=True,
                out=out,
            )
            try:
                sess.handle_line("/settings vault_key_cache session")
                self.assertEqual(sess.vault_key_cache, "session")
                with mock.patch.dict("os.environ", {"GIN_VAULT_PASSPHRASE": "unit-pw-123"}):
                    sess.handle_line(f"/vault init {root / 'remote_dir'}")
                    self.assertTrue(sess.vault_enabled)
                    self.assertTrue((root / "vault.enc").is_file())

                    sess.handle_line("/vault sync")
                    self.assertTrue((root / "remote_dir" / "vault.enc").is_file())

                    sess.handle_line("/vault lock")
                    self.assertIn("locked & wiped plaintext", out.getvalue())
                    sess.handle_line("/vault unlock")
                    self.assertIn("unlocked", out.getvalue())

                saved = load_settings(set_p)
                self.assertEqual(saved["vault_key_cache"], "session")
                self.assertTrue(saved["vault_enabled"])
            finally:
                sess.shutdown()

    def test_vault_wizard_ssh_key_and_non_interactive_setup(self) -> None:
        from core.settings import load_settings
        from scripts.vault_wizard import ensure_vault_ssh_key, main as vw_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ssh_dir = root / "ssh"
            priv, pub, added1 = ensure_vault_ssh_key(ssh_dir=ssh_dir, git_host="github.com")
            self.assertTrue(priv.is_file())
            self.assertIn("ssh-ed25519", pub)
            self.assertTrue(added1)
            cfg_txt = (ssh_dir / "config").read_text(encoding="utf-8")
            self.assertIn("Host gin-vault", cfg_txt)
            # Re-running is idempotent and preserves existing Host stanza without duplication
            _priv2, _pub2, added2 = ensure_vault_ssh_key(ssh_dir=ssh_dir, git_host="github.com")
            self.assertFalse(added2)
            self.assertEqual((ssh_dir / "config").read_text(encoding="utf-8").count("Host gin-vault"), 1)

            data_d = root / "data"
            set_p = root / "settings.json"
            sync_d = root / "sync_dir"
            inputs = iter(["2", str(sync_d), "session", "y"])
            with mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)):
                with mock.patch.dict("os.environ", {"GIN_VAULT_PASSPHRASE": "wizard-test-pw"}):
                    with mock.patch("scripts.vault_wizard.BASE_DIR", root):
                        rc = vw_main(["--data-dir", str(data_d), "--settings-path", str(set_p)])
            self.assertEqual(rc, 0)
            self.assertTrue((data_d / "vault.enc").is_file())
            self.assertTrue((sync_d / "vault.enc").is_file())
            cfg_loaded = load_settings(set_p)
            self.assertTrue(cfg_loaded["vault_enabled"])
            self.assertEqual(cfg_loaded["vault_key_cache"], "session")
            self.assertTrue(cfg_loaded["vault_auto_sync"])

    def test_online_token_savers_prefix_cache_zero_token_scout_and_no_cascade(self) -> None:
        from engine.adapters import LlamaChatError
        from engine.executor import StepExecutor
        from engine.scout import make_step_scout_fn

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(5):
                (root / f"mod_{idx}.py").write_text(f"def fn_{idx}():\n    return {idx}\n", encoding="utf-8")

            # 1. Online scout uses 0 LLM turns (deterministic scan only)
            llm_calls: list[int] = []
            scout_fn = make_step_scout_fn(
                chat_fn=lambda _m, _d: (llm_calls.append(1) or ("should not run", "stop")),
                online_mode_fn=lambda: "online",
            )
            brief = scout_fn(
                {"goal": "inspect mod_1"},
                {"id": 1, "instruction": "inspect fn_1 in mod_1.py"},
                AgentState(cwd=str(root)),
            )
            self.assertIsNotNone(brief)
            self.assertEqual(llm_calls, [])

            # 2. Online auto-swarm-rescue stays disabled on blocked steps (no 3x parallel burn)
            out = io.StringIO()
            ex = StepExecutor(
                chat_fn=lambda _m, _d: ("status: blocked", "stop"),
                tool_fn=lambda _r, _s: None,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                enable_auto_swarm_rescue=True,
                online_mode_fn=lambda: "online",
                max_replans=0,
            )
            with mock.patch("engine.swarm.race_best_of_n_step") as m_race:
                with mock.patch("engine.swarm.can_isolate_swarm", return_value=True):
                    ex.run_until_done(
                        AgentState(cwd=str(root)),
                        {"goal": "t", "status": "active", "steps": [{"id": 1, "instruction": "stuck step", "status": "pending"}]},
                    )
                m_race.assert_not_called()

            # 3. Chat keeps msgs[0] immutable (KV/prefix cache) AND stops on single remote 429 error (no 3-tier cascade)
            seen_sys: list[str] = []
            call_count = 0

            def _chat_probe(msgs, _dec):
                nonlocal call_count
                call_count += 1
                seen_sys.append(str(msgs[0].get("content") or ""))
                if call_count >= 3:
                    raise LlamaChatError("rate limited", status_code=429)
                return f"reply {call_count}", "stop"

            sess = ReplSession(
                state=AgentState(cwd=str(root)),
                plan_path=root / "p2.json",
                state_path=root / "s2.md",
                out=out,
                chat_fn=_chat_probe,
            )
            try:
                sess.online_mode = "online"
                sess.handle_line("first distinct question")
                sess.handle_line("second totally different query")
                self.assertEqual(len(seen_sys), 2)
                self.assertEqual(seen_sys[0], seen_sys[1])

                calls_before_err = call_count
                sess.handle_line("triggers 429 error")
                self.assertEqual(call_count, calls_before_err + 1)
            finally:
                sess.shutdown()

    def test_mullvad_relay_rotation_and_stall_recovery(self) -> None:
        from core.settings import load_settings
        from engine.chat_client import make_chat_fn
        from engine.remote import rotate_mullvad_relay
        from engine.router import RouteDecision

        commands_run: list[list[str]] = []
        state = {"relay": "ch-zrh-wg-202"}

        def _fake_mullvad(argv, **_kw):
            commands_run.append(list(argv))
            if argv[1:] == ["status"]:
                return subprocess.CompletedProcess(argv, 0, stdout=f"Connected\n    Relay: {state['relay']}\n", stderr="")
            if len(argv) >= 5 and argv[1:4] == ["relay", "set", "location"]:
                loc = argv[4]
                state["relay"] = f"{loc}-sto-wg-001"
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with mock.patch("shutil.which", return_value="/usr/bin/mullvad"):
            with mock.patch("subprocess.run", side_effect=_fake_mullvad):
                ok_rot, msg_rot = rotate_mullvad_relay(["ch", "se"])
        self.assertTrue(ok_rot, msg_rot)
        self.assertEqual(state["relay"], "se-sto-wg-001")
        self.assertIn("rotated -> se-sto-wg-001", msg_rot)

        # Auto-rotate recovery in make_chat_fn on Mullvad DNS stall
        class _FakeSrv:
            base_url = "http://127.0.0.1:8080"

            def check_health(self):
                return False

        st = AgentState(cwd="/tmp")
        chat_fn = make_chat_fn(
            st,
            _FakeSrv(),
            online_mode="online",
            require_vpn="mullvad",
            vpn_autorotate=True,
            use_heartbeat=False,
        )
        attempts = {"n": 0}

        def _fake_stream(*_a, **_kw):
            attempts["n"] += 1
            if attempts["n"] == 1:
                from engine.adapters import LlamaChatError

                raise LlamaChatError("LLM stream failed: Temporary failure in name resolution")
            return "recovered after rotate", "stop"

        with mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-nano-rotatetest12345"}):
            with mock.patch("engine.chat_client.stream_llama_chat", side_effect=_fake_stream):
                with mock.patch("engine.chat_client.maybe_autorotate_vpn", return_value=(True, "rotated -> nl")) as m_rot:
                    reply, reason = chat_fn([{"role": "user", "content": "hi"}], RouteDecision("xl", "", False, "test"))
        self.assertEqual(reply, "recovered after rotate")
        self.assertEqual(reason, "stop")
        m_rot.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            set_p = Path(tmp) / "settings.json"
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "p.json",
                state_path=Path(tmp) / "s.md",
                settings_path=set_p,
                persist_settings=True,
                out=out,
            )
            try:
                sess.handle_line("/online rotate auto 30")
                self.assertTrue(sess.vpn_autorotate)
                self.assertEqual(sess.vpn_rotate_minutes, 30)
                saved = load_settings(set_p)
                self.assertTrue(saved["vpn_autorotate"])
                self.assertEqual(saved["vpn_rotate_minutes"], 30)
            finally:
                sess.shutdown()

    def test_termux_phone_vpn_clipboard_voice_and_tts(self) -> None:
        from engine.media_ops import native_listen, native_speak
        from engine.remote import check_mullvad_status, is_termux
        from ui.async_term import _copy_to_system_clipboard

        with mock.patch.dict("os.environ", {"TERMUX_VERSION": "0.118.0", "PREFIX": "/data/data/com.termux/files/usr"}):
            self.assertTrue(is_termux())

            # Android VPN interface detected when desktop mullvad CLI is absent
            with mock.patch("shutil.which", side_effect=lambda n: "/system/bin/ip" if n == "ip" else None):
                with mock.patch(
                    "subprocess.run",
                    return_value=subprocess.CompletedProcess(["ip"], 0, stdout="12: tun0: <POINTOPOINT,UP>\n", stderr=""),
                ):
                    ok_vpn, vpn_msg = check_mullvad_status()
            self.assertTrue(ok_vpn)
            self.assertIn("tun0", vpn_msg)

            # Termux clipboard, STT, and TTS
            with mock.patch("shutil.which", side_effect=lambda n: f"/usr/bin/{n}" if n.startswith("termux-") else None):
                with mock.patch("engine.media_ops._can_import_python_whisper", return_value=""), mock.patch("engine.media_ops._termux_stt_available", return_value=(True, "ok")):
                    with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["termux"], 0, stdout="hello from phone\n", stderr="")) as m_run:
                        self.assertTrue(_copy_to_system_clipboard("yanked text"))
                        ok_v, txt_v = native_listen(5)
                        self.assertTrue(ok_v, txt_v)
                        self.assertEqual(txt_v, "hello from phone")
                        tts_res = native_speak("reading aloud")
                        self.assertIn("termux-tts", tts_res)
                        self.assertGreaterEqual(m_run.call_count, 3)

    def test_audit_fixes_kokoro_auto_fr_openverse_fallback_and_snap_retry(self) -> None:
        from engine.asset_ops import native_snap
        from engine.media_ops import native_speak
        from engine.web_ops import reset_web_budget, search_commons_images

        # 1. Kokoro auto mode selects af_kore for English & ff_siwis (--lang fr-fr) for French, and finds paplay
        seen_cmds: list[list[str]] = []

        def _fake_run_kokoro(cmd, capture_output=True, text=True, timeout=120, input=None):
            seen_cmds.append(list(cmd))
            if "kokoro-tts" in str(cmd[0]):
                Path(cmd[2]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch(
                "engine.media_ops.shutil.which",
                side_effect=lambda n: f"/usr/bin/{n}" if n in ("kokoro-tts", "paplay") else None,
            ),
            mock.patch("engine.media_ops.get_voice_mode", return_value="auto"),
            mock.patch("engine.media_ops.subprocess.run", side_effect=_fake_run_kokoro),
        ):
            r_en = native_speak("Hello world test")
            r_fr = native_speak("Bonjour à tous les amis merci")
            self.assertIn("kokoro:af_kore", r_en)
            self.assertIn("kokoro:ff_siwis", r_fr)
            self.assertIn("--lang", seen_cmds[0])
            self.assertEqual(seen_cmds[0][seen_cmds[0].index("--lang") + 1], "en-us")
            self.assertEqual(seen_cmds[2][seen_cmds[2].index("--lang") + 1], "fr-fr")
            self.assertEqual(seen_cmds[1][0], "/usr/bin/paplay")

        # 2. Wikimedia cirrussearch-too-busy-error falls back cleanly to Openverse CC API
        reset_web_budget()

        def _fake_json(url, timeout=10.0, allow_tor=True, charge_budget=True, headers=None):
            if "commons.wikimedia.org" in url:
                return {"error": {"code": "cirrussearch-too-busy-error", "info": "Search busy"}}, False
            if "api.openverse.org" in url:
                return {"results": [{"title": "Mountain", "url": "https://img.example/m.jpg", "license": "cc0", "creator": "Alice"}]}, False
            return {}, False

        with mock.patch("engine.web_ops._http_get_json", side_effect=_fake_json):
            res_img = search_commons_images("mountain")
        self.assertIn("openverse images results", res_img)
        self.assertIn("https://img.example/m.jpg", res_img)

        # 3. native_snap retries with --no-sandbox --disable-dev-shm-usage --user-data-dir when initial launch fails
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "shot.png"
            snap_calls: list[list[str]] = []

            def _fake_snap(argv, capture_output=True, text=True, timeout=30):
                snap_calls.append(list(argv))
                if len(snap_calls) == 1:
                    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Failed to create headless user data directory container.")
                out_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x11" * 12000)
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

            with (
                mock.patch("engine.asset_ops.shutil.which", return_value="/usr/bin/chromium"),
                mock.patch("engine.asset_ops.subprocess.run", side_effect=_fake_snap),
            ):
                snap_res = native_snap(f"https://example.com | {out_png}", cwd=tmp)
            self.assertIn("[snap] captured", snap_res)
            self.assertEqual(len(snap_calls), 2)
            self.assertIn("--no-sandbox", snap_calls[1])
            self.assertIn("--disable-dev-shm-usage", snap_calls[1])
            self.assertTrue(any(a.startswith("--user-data-dir=") for a in snap_calls[1]))

    def test_context_cost_and_pin_add_drop_commands(self) -> None:
        from cli import ReplSession
        from core.state import AgentState
        from engine.cmd_registry import SLASH_COMMANDS
        from engine.repl_turns import build_pinned_files_context, expand_inline_attachments

        self.assertIn("/context", SLASH_COMMANDS)
        self.assertIn("/pin", SLASH_COMMANDS)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            (tmp_p / "mod.py").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            sess = ReplSession(
                state=AgentState(cwd=str(tmp_p)),
                headless=True,
                chat_fn=lambda msgs, dec: ("ok", "xs"),
                sessions_dir=tmp_p / "sess",
                settings_path=tmp_p / "settings.json",
                events_path=tmp_p / "events.jsonl",
                plan_path=tmp_p / "plan.json",
                heartbeat_path=tmp_p / "hb.json",
            )
            sess._remote_start_balance_usd = 10.0
            sess._remote_balance_usd = 9.75
            sess.online_mode = "online"
            sess.state.msgs = [
                {"role": "system", "content": "Base rules\n\n# memory.md (reference excerpt)\nm1"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ]

            lines: list[str] = []
            rendered: list[str] = []
            sess._println = lambda s="": lines.append(str(s))
            orig_render = sess._print_renderable

            def _cap_render(obj):
                from io import StringIO
                from rich.console import Console
                buf = StringIO()
                Console(file=buf, width=100, force_terminal=False).print(obj)
                rendered.append(buf.getvalue())

            sess._print_renderable = _cap_render

            self.assertTrue(sess.handle_line("/pin @mod.py#L2-L3"))
            self.assertEqual(sess.state.pinned_files, ["mod.py#L2-L3"])
            self.assertIn("pinned @mod.py#L2-L3", "\n".join(lines))

            pinned_blk = build_pinned_files_context(sess.state.pinned_files, cwd=str(tmp_p))
            self.assertIn("2: line2", pinned_blk)
            self.assertNotIn("1: line1", pinned_blk)
            self.assertEqual(
                build_pinned_files_context(sess.state.pinned_files, cwd=str(tmp_p), exclude_refs={"mod.py#L2-L3"}),
                "",
            )
            attached = expand_inline_attachments(sess, "check @mod.py#L1-L2")
            self.assertIn("1: line1", attached)

            lines.clear()
            rendered.clear()
            self.assertTrue(sess.handle_line("/cost"))
            ctx_out = "\n".join(lines) + "\n" + "\n".join(rendered)
            self.assertIn("cache=static msgs[0] (KV cache ON)", ctx_out)
            self.assertTrue("Pinned files (/pin)" in ctx_out or "pinned(1)=" in ctx_out, ctx_out)
            self.assertIn("balance=$9.75", ctx_out)
            self.assertIn("session_spent=$0.2500", ctx_out)
            sess._print_renderable = orig_render

            lines.clear()
            self.assertTrue(sess.handle_line("/drop @mod.py#L2-L3"))
            self.assertEqual(sess.state.pinned_files, [])
            self.assertIn("dropped @mod.py#L2-L3", "\n".join(lines))

    def test_online_models_handles_timeout_gracefully(self) -> None:
        from cli import ReplSession
        from core.state import AgentState
        from engine.remote import fetch_remote_models

        with mock.patch("engine.remote.open_remote_request", side_effect=TimeoutError("The read operation timed out")):
            self.assertEqual(fetch_remote_models(require_vpn="off"), [])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sess = ReplSession(
                state=AgentState(cwd=str(tmp_p)),
                headless=True,
                chat_fn=lambda msgs, dec: ("ok", "xs"),
                sessions_dir=tmp_p / "sess",
                settings_path=tmp_p / "settings.json",
                events_path=tmp_p / "events.jsonl",
                plan_path=tmp_p / "plan.json",
                heartbeat_path=tmp_p / "hb.json",
            )
            lines: list[str] = []
            sess._println = lambda s="": lines.append(str(s))
            with mock.patch("engine.remote.fetch_remote_models", side_effect=TimeoutError("The read operation timed out")):
                self.assertTrue(sess.handle_line("/online models coding"))
            self.assertIn("timed out", "\n".join(lines))

    def test_nanogpt_catalog_filter_data_rerank_and_reuse_refs(self) -> None:
        import io
        import json
        import shutil
        import sqlite3
        from PIL import Image, ImageDraw
        from engine.asset_ops import native_gen_3d
        from engine.memory_ops import recall_prompt_memories
        from engine.remote import (
            fetch_nanogpt_subscription_usage,
            fetch_remote_models,
            send_remote_data_request,
            send_remote_rerank,
            send_remote_tts,
        )
        from engine.web_ops import fetch_url, web_search

        seen_urls: list[str] = []

        class _FakeResp:
            def __init__(self, body: bytes, status: int = 200) -> None:
                self._buf = io.BytesIO(body)
                self.status = status
            def read(self, *args):
                return self._buf.read(*args)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_open_remote(req, **kw):
            url = req.full_url
            seen_urls.append(url)
            if "/models" in url:
                payload = {
                    "data": [
                        {"id": "TEE/paused-one", "status": "paused", "context_length": 32000},
                        {"id": "TEE/unavailable-one", "available": False, "context_length": 32000},
                        {"id": "TEE/expensive-one", "context_length": 64000, "pricing": {"prompt": "2.00", "completion": "6.00"}},
                        {"id": "TEE/unpriced-one", "context_length": 64000},
                        {"id": "TEE/qwen3.8-27b", "context_length": 64000, "pricing": {"prompt": "0.15", "completion": "0.45"}},
                    ]
                }
                return _FakeResp(json.dumps(payload).encode())
            if "/subscription/v1/usage" in url:
                return _FakeResp(json.dumps({"active": False, "routing": {"recommendedMode": "paygo"}}).encode())
            if url.endswith("/api/web"):
                return _FakeResp(json.dumps({"data": [{"title": "NG Hit", "url": "https://example.org", "content": "ok"}]}).encode())
            if url.endswith("/api/scrape-urls"):
                return _FakeResp(json.dumps({"success": True, "data": [{"url": "https://example.org", "markdown": "# Scraped"}]}).encode())
            if url.endswith("/rerank"):
                return _FakeResp(json.dumps({"results": [{"index": 2}, {"index": 0}]}).encode())
            if url.endswith("/audio/speech"):
                return _FakeResp(b"ID3" + b"\x00" * 128)
            raise AssertionError(f"unexpected url: {url}")

        with mock.patch("engine.remote.open_remote_request", side_effect=fake_open_remote):
            with mock.patch.dict(os.environ, {"GIN_REMOTE_API_KEY": "sk-test-1234567890abcdef"}, clear=False):
                with tempfile.TemporaryDirectory() as tmp:
                    cache_p = Path(tmp) / "cache.json"
                    with mock.patch("engine.remote.REMOTE_MODELS_CACHE_PATH", cache_p):
                        models = fetch_remote_models(lane="tee", require_vpn="off", limit=2)
                        models_all = fetch_remote_models(lane="tee", require_vpn="off", limit=10)
                self.assertEqual([m["id"] for m in models], ["TEE/qwen3.8-27b", "TEE/expensive-one"])
                self.assertEqual([m["id"] for m in models_all], ["TEE/qwen3.8-27b", "TEE/expensive-one", "TEE/unpriced-one"])
                self.assertEqual(models[0]["prompt_price"], "0.15")

                sub_u = fetch_nanogpt_subscription_usage(require_vpn="off")
                self.assertEqual(sub_u["routing"]["recommendedMode"], "paygo")

                ok_w, res_w = send_remote_data_request("web/search", {"query": "test"}, require_vpn="off")
                self.assertTrue(ok_w)
                self.assertEqual(res_w["data"][0]["title"], "NG Hit")

                ok_s, res_s = send_remote_data_request("url/scrape", {"urls": ["https://example.org"]}, require_vpn="off")
                self.assertTrue(ok_s)
                self.assertTrue(res_s["success"])

                ok_r, order = send_remote_rerank("alpha", ["doc0", "doc1", "doc2"], require_vpn="off")
                self.assertTrue(ok_r)
                self.assertEqual(order, [2, 0])

                ok_t, audio = send_remote_tts("hello", require_vpn="off")
                self.assertTrue(ok_t)
                self.assertGreater(len(audio), 64)

        self.assertIn("https://api.nano-gpt.com/api/web", seen_urls)
        self.assertIn("https://api.nano-gpt.com/api/scrape-urls", seen_urls)

        # Web search & fetch fallback work in hybrid mode and stay disabled offline
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"GIN_ONLINE_MODE": "hybrid", "GIN_REMOTE_API_KEY": "sk-test-1234567890abcdef", "GIN_REQUIRE_VPN": "off"}, clear=False):
                with mock.patch("engine.web_ops._ddg_instant_search", return_value=([], False)):
                    with mock.patch("engine.web_ops._wiki_search_api", return_value=([], False)):
                        with mock.patch("engine.remote.open_remote_request", side_effect=fake_open_remote):
                            w_res = web_search("unusual niche query xyz999")
                            self.assertIn("NG Hit", w_res)
                            with mock.patch("engine.web_ops._open_http", side_effect=RuntimeError("HTTP Error 403: Forbidden")):
                                f_res = fetch_url("https://example.org/docs", cwd=tmp)
                                self.assertIn("nanogpt-scrape", f_res)
                                self.assertIn("# Scraped", f_res)

        # Privacy-gated memory rerank: skipped under default remote_memory=tee, active under allow
        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "mem.db"
            conn = sqlite3.connect(str(db_p))
            conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, kind TEXT, scope TEXT, key_text TEXT, content TEXT)")
            conn.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(key_text, content, content='memories', content_rowid='id')")
            for idx, txt in enumerate(("rust crate alpha", "rust crate beta", "rust crate gamma", "rust crate delta"), start=1):
                conn.execute("INSERT INTO memories VALUES (?, 'fact', 'project', 'rust', ?)", (idx, txt))
                conn.execute("INSERT INTO memories_fts(rowid, key_text, content) VALUES (?, 'rust', ?)", (idx, txt))
            conn.commit()
            conn.close()
            with mock.patch("engine.remote.send_remote_rerank", return_value=(True, [3, 0])) as m_rr:
                with mock.patch.dict(os.environ, {"GIN_ONLINE_MODE": "hybrid", "GIN_REMOTE_MEMORY": "tee", "GIN_REMOTE_API_KEY": "sk-test-1234567890abcdef"}, clear=False):
                    _ = recall_prompt_memories("rust crate", limit=2, db_path=db_p)
                    self.assertEqual(m_rr.call_count, 0)
                with mock.patch.dict(os.environ, {"GIN_ONLINE_MODE": "hybrid", "GIN_REMOTE_MEMORY": "allow", "GIN_REMOTE_API_KEY": "sk-test-1234567890abcdef"}, clear=False):
                    out_allow = recall_prompt_memories("rust crate", limit=2, db_path=db_p)
                    self.assertEqual(m_rr.call_count, 1)
                    self.assertTrue(out_allow.startswith("- [fact/project] (rust): rust crate alpha"))

        # reuse-refs skips paid remote_edit_image when cached split PNGs and *_refs already exist
        if shutil.which("blender"):
            import subprocess
            import trimesh

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "hero.png"
                Image.new("RGBA", (256, 256), (0, 0, 0, 0)).save(src)
                pdir = root / "hero_out_parts"
                pdir.mkdir(parents=True)
                for fn, rect in (
                    ("00_master_cutout.png", [40, 20, 216, 236]),
                    ("head_front.png", [95, 20, 161, 100]),
                    ("body_front.png", [40, 90, 216, 236]),
                ):
                    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
                    ImageDraw.Draw(im).rectangle(rect, fill=(200, 170, 150, 255))
                    im.save(pdir / fn)
                for stem in ("body", "head"):
                    rd = pdir / f"{stem}_refs"
                    rd.mkdir()
                    for vfn in ("01_front.png", "02_side_left.png", "03_side_right.png", "04_back.png"):
                        Image.new("RGBA", (64, 64), (200, 170, 150, 255)).save(rd / vfn)

                real_subproc_run = subprocess.run

                def _fake_sub(argv, **kw):
                    if any("hunyuan3d" in str(t) for t in argv):
                        out_f = Path(argv[argv.index("--out") + 1])
                        m = trimesh.creation.icosphere(subdivisions=1, radius=0.3) if "head" in out_f.stem else trimesh.creation.box(extents=[0.5, 1.2, 0.3])
                        m.export(str(out_f))
                        return mock.Mock(returncode=0, stdout="", stderr="")
                    return real_subproc_run(argv, **kw)

                with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                    with mock.patch("engine.remote.remote_edit_image", return_value=(False, "should not be called for cached")) as m_edit:
                        with mock.patch("engine.asset_ops.subprocess.run", side_effect=_fake_sub):
                            res = native_gen_3d(
                                f"paladin | {root / 'hero_out.glb'} | img:{src} | split:fast | reuse-refs | draft",
                                cwd=tmp,
                                online_mode="hybrid",
                                require_vpn="off",
                            )
                self.assertIn("[3d] assembled", res)
                self.assertEqual(m_edit.call_count, 0)

    def test_learnharness_inspired_consolidation_cache_heal_and_prompts(self) -> None:
        import json
        import sqlite3
        from cli import ReplSession
        from core.state import AgentState
        from engine.chat_client import (
            _extract_prompt_cache_counts,
            get_prompt_cache_stats,
            record_prompt_cache_usage,
            reset_prompt_cache_stats,
        )
        from engine.cli_helpers import get_planner_system_prompt
        from engine.consolidate import (
            COVERAGE_LEDGER_FILENAME,
            _simplify_consolidation_merges,
            run_consolidation,
        )
        from engine.memory_ops import _open_memory_db
        from engine.step_diag import get_executor_system_prompt
        from engine.tool_norm import normalize_tool_syntax

        # 1) Deterministic exact-duplicate collapse + transitive merge simplification + coverage JSONL ledger
        flat = _simplify_consolidation_merges(
            [
                {"keep_id": 11, "drop_ids": [12], "kind": "fact", "key_text": "k", "merged_content": "v"},
                {"keep_id": 10, "drop_ids": [11], "kind": "fact", "key_text": "k", "merged_content": "v"},
            ]
        )
        self.assertEqual(len(flat), 1)
        self.assertEqual(flat[0]["keep_id"], 10)
        self.assertEqual(sorted(flat[0]["drop_ids"]), [11, 12])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_db = root / "memory.db"
            tr_db = root / "traces.db"
            conn = _open_memory_db(mem_db)
            conn.execute(
                "INSERT INTO memories (kind, scope, key_text, content, content_hash) VALUES ('fact', 'global', 'uv', 'Use uv venv always.', 'h1')"
            )
            conn.execute(
                "INSERT INTO memories (kind, scope, key_text, content, content_hash) VALUES ('fact', 'global', '', '  use   uv venv always  ', 'h2')"
            )
            conn.commit()
            conn.close()

            with mock.patch("engine.consolidate.request_local_consolidation") as m_llm:
                rep = run_consolidation(
                    repo_path=root,
                    memory_db_path=mem_db,
                    traces_db_path=tr_db,
                )
            self.assertEqual(m_llm.call_count, 0)
            self.assertFalse(rep.llm_called)
            self.assertEqual(rep.memories_merged, 1)
            ledger_p = root / COVERAGE_LEDGER_FILENAME
            self.assertTrue(ledger_p.is_file())
            last_row = json.loads(ledger_p.read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertEqual(last_row["memories_merged"], 1)
            self.assertEqual(last_row["model"], "deterministic")

        # 2) Observed KV cache-hit ratio tracking across llama.cpp timings + OpenAI usage
        reset_prompt_cache_stats()
        c_llama = _extract_prompt_cache_counts({"timings": {"cache_n": 1200, "prompt_n": 300}})
        self.assertEqual(c_llama, (1200, 300, 0))
        c_oai = _extract_prompt_cache_counts({"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800}}})
        self.assertEqual(c_oai, (800, 200, 0))
        record_prompt_cache_usage(*c_llama)
        record_prompt_cache_usage(*c_oai)
        stats = get_prompt_cache_stats()
        self.assertAlmostEqual(float(stats["hit_rate"]), 0.80, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sess = ReplSession(
                state=AgentState(cwd=str(tmp_p)),
                headless=True,
                chat_fn=lambda msgs, dec: ("ok", "xs"),
                sessions_dir=tmp_p / "sess",
                settings_path=tmp_p / "settings.json",
                events_path=tmp_p / "events.jsonl",
                plan_path=tmp_p / "plan.json",
                heartbeat_path=tmp_p / "hb.json",
            )
            lines: list[str] = []
            sess._println = lambda s="": lines.append(str(s))
            sess.handle_line("/context")
            self.assertIn("80.0%", "\n".join(lines))
        reset_prompt_cache_stats()

        # 3) Universal tool argument healing (nested JSON string + path= debris + float line numbers)
        norm_json = normalize_tool_syntax(
            '<tool_call>{"name":"read","arguments":"{\\"path\\": \\"path=foo.py,\\", \\"start\\": \\"10.0\\", \\"end\\": \\"\\\\\\"40\\\\\\"\\"}"}</tool_call>'
        )
        self.assertEqual(norm_json, "[tool] read foo.py 10 40")
        norm_inline = normalize_tool_syntax("[tool] read path=<src/app.py>, 1 50")
        self.assertEqual(norm_inline, "[tool] read src/app.py 1 50")

        # 4) Phase-scoped prompt overrides (.prometheus/prompts/<phase>.md) ignored in incognito
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / ".prometheus" / "prompts"
            pdir.mkdir(parents=True)
            (pdir / "executor.md").write_text("Prefer pytest -q first.", encoding="utf-8")
            (pdir / "planner.md").write_text("Keep steps under 5.", encoding="utf-8")
            ex_p = get_executor_system_prompt(cwd=tmp)
            pl_p = get_planner_system_prompt(cwd=tmp)
            self.assertIn("Prefer pytest -q first.", ex_p)
            self.assertIn("Keep steps under 5.", pl_p)
            self.assertNotIn("Prefer pytest -q first.", get_executor_system_prompt(cwd=tmp, incognito=True))

    def test_mapgen_adaptive_online_ctx_and_teach_mode(self):
        import json
        from unittest.mock import patch

        from cli import ReplSession
        from engine.remote import (
            ONLINE_SOFT_CTX_CAP,
            compute_effective_ctx_limit,
            save_cached_remote_models,
        )
        from engine.step_diag import get_executor_system_prompt
        from gintools.mapgen import scan_modules

        # 1) mapgen namespace-package import graph discovery
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir()
            (root / "engine").mkdir()
            (root / "core" / "state.py").write_text("X = 1\n", encoding="utf-8")
            (root / "engine" / "helper.py").write_text("def h():\n    return 1\n", encoding="utf-8")
            (root / "engine" / "worker.py").write_text(
                "from core.state import X\nfrom .helper import h\n\ndef run_work():\n    return X + h()\n",
                encoding="utf-8",
            )
            idx = scan_modules(root)
            self.assertGreaterEqual(idx["stats"]["edges"], 2)
            self.assertIn("core/state.py", idx["edges"].get("engine/worker.py", []))
            self.assertIn("engine/helper.py", idx["edges"].get("engine/worker.py", []))

        # 2) Adaptive online context limit honors cached context_length up to soft cap while keeping hybrid local-safe
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_file = root / "remote_models_cache.json"
            save_cached_remote_models(
                [
                    {"id": "deepseek/deepseek-reasoner", "context_length": 200_000},
                    {"id": "small/model", "context_length": 16_384},
                ],
                cache_path=cache_file,
            )
            eff_off, m_off = compute_effective_ctx_limit(
                local_ctx=32_768, online_mode="offline", cache_path=cache_file
            )
            self.assertEqual(eff_off, 32_768)
            self.assertEqual(m_off["source"], "local")

            eff_hyb, m_hyb = compute_effective_ctx_limit(
                local_ctx=32_768,
                online_mode="hybrid",
                remote_model="deepseek/deepseek-reasoner",
                cache_path=cache_file,
            )
            self.assertEqual(eff_hyb, 32_768)
            self.assertEqual(m_hyb["source"], "hybrid_local_safe")

            eff_on, m_on = compute_effective_ctx_limit(
                local_ctx=32_768,
                online_mode="online",
                remote_model="deepseek/deepseek-reasoner",
                cache_path=cache_file,
            )
            self.assertEqual(eff_on, ONLINE_SOFT_CTX_CAP)
            self.assertEqual(m_on["source"], "remote_capped")
            self.assertEqual(m_on["model_ctx"], 200_000)

            eff_small, _ = compute_effective_ctx_limit(
                local_ctx=32_768,
                online_mode="online",
                remote_model="small/model",
                cache_path=cache_file,
            )
            self.assertEqual(eff_small, 16_384)

            # Session `/context`, auto-compaction avoidance when online, `/codemap`, and `/teach`
            seen_calls: list[list[dict]] = []

            def _fake_chat(msgs, decision):
                seen_calls.append(list(msgs))
                return "Direct answer.\nWhy / How it works: keeps prefix cache stable.", "stop"

            data_dir = root / "data"
            ws = root / "ws"
            ws.mkdir()
            (ws / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")

            with patch("engine.remote.REMOTE_MODELS_CACHE_PATH", cache_file):
                sess = ReplSession(
                    state=AgentState(cwd=str(ws)),
                    headless=True,
                    chat_fn=_fake_chat,
                    sessions_dir=data_dir / "sess",
                    settings_path=data_dir / "settings.json",
                    events_path=data_dir / "events.jsonl",
                    plan_path=data_dir / "plan.json",
                    heartbeat_path=data_dir / "hb.json",
                    persist_settings=True,
                )
                lines: list[str] = []
                sess._println = lambda s="": lines.append(str(s))

                sess.online_mode = "online"
                sess.remote_model = "deepseek/deepseek-reasoner"
                sess.handle_line("/context")
                ctx_out = "\n".join(lines)
                self.assertIn("96,000", ctx_out)
                self.assertIn("200,000", ctx_out)

                # Fill ~22k tokens of history (> 65% of 32k, < 65% of 96k): must NOT compact in online mode
                for i in range(12):
                    sess.state.msgs.append({"role": "user", "content": f"q{i} " + ("x" * 2700)})
                    sess.state.msgs.append({"role": "assistant", "content": f"a{i} " + ("y" * 2700)})
                before_len = len(sess.state.msgs)
                sess._run_chat_turn("short follow-up")
                self.assertGreaterEqual(len(sess.state.msgs), before_len + 2)

                # `/codemap` outputs ranked file symbols
                lines.clear()
                sess.handle_line("/codemap app")
                self.assertIn("app.py", "\n".join(lines))
                self.assertIn("greet", "\n".join(lines))

                # 3) `/teach` toggle updates chat msgs[0] without touching executor prompt + one-shot `/teach app.py`
                sess.handle_line("/teach brief")
                self.assertEqual(sess.teach_mode, "brief")
                self.assertIn("TEACHER LENS (brief)", sess.state.msgs[0]["content"])
                self.assertNotIn("TEACHER LENS", get_executor_system_prompt(cwd=str(ws)))

                sess.handle_line("/teach off")
                self.assertEqual(sess.teach_mode, "off")
                self.assertNotIn("TEACHER LENS", sess.state.msgs[0]["content"])

                seen_calls.clear()
                sess.handle_line("/teach app.py")
                self.assertEqual(sess.teach_mode, "off")
                self.assertTrue(seen_calls)
                self.assertIn("TEACHER LENS (deep)", seen_calls[-1][0]["content"])
                self.assertIn("def greet(name):", seen_calls[-1][-1]["content"])

                # Persistent teach_mode reload + post-/do debrief
                sess.handle_line("/teach brief")
                saved_settings = json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_settings.get("teach_mode"), "brief")
                from types import SimpleNamespace
                from engine.teach import emit_post_do_teach_debrief

                lines.clear()
                emit_post_do_teach_debrief(
                    sess,
                    {"goal": "Add greet helper", "steps": [{"text": "Add greet", "status": "done", "files": ["app.py"]}]},
                    SimpleNamespace(plan_status="done"),
                )
                self.assertIn("[teach debrief (brief)]", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
