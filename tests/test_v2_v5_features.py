"""Unit and integration tests for prometheus v5.1+ features (sessions, @attachments, diff/commit, cache, critic, MCP, voice)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

from cli import ReplSession
from core.sessions import (
    compact_conversation_messages,
    list_chat_sessions,
    load_chat_session,
    save_chat_session,
)
from core.state import AgentState


def _write_test_png(path: Path, w: int = 4, h: int = 4) -> None:
    def _ck(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = b"".join(b"\x00" + b"\x40\x80\xc0\xff" * w for _ in range(h))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _ck(b"IHDR", ihdr) + _ck(b"IDAT", zlib.compress(rows)) + _ck(b"IEND", b""))


class TestSessionsCompactionAndAttachments(unittest.TestCase):
    def test_session_store_compact_history_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sessions"
            msgs = [{"role": "system", "content": "sys"}]
            for idx in range(1, 9):
                msgs.append({"role": "user", "content": f"fix bug #{idx} in engine/mod{idx}.py"})
                msgs.append({"role": "assistant", "content": f"Updated engine/mod{idx}.py cleanly."})

            p1 = save_chat_session("s-one", msgs, cwd=tmp, sessions_dir=sdir)
            self.assertIsNotNone(p1)
            listed = list_chat_sessions(sdir)
            self.assertEqual(len(listed), 1)
            self.assertIn("fix bug #1", listed[0]["title"])

            compacted, dropped = compact_conversation_messages(msgs, keep_recent_msgs=4)
            self.assertGreater(dropped, 0)
            self.assertEqual(compacted[0]["role"], "system")
            self.assertIn("Session Recap", compacted[1]["content"])

            loaded = load_chat_session("fix bug #1", sessions_dir=sdir)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["id"], "s-one")

            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                sessions_dir=sdir,
                persist_settings=True,
                out=out,
            )
            try:
                sess.handle_line("/history")
                self.assertIn("s-one", out.getvalue())
                sess.handle_line("/resume s-one")
                self.assertEqual(sess.session_id, "s-one")
                self.assertGreater(len(sess.state.msgs), 10)
                sess.handle_line("/compact")
                self.assertIn("compacted", out.getvalue())
            finally:
                sess.shutdown()

    def test_inline_at_file_and_image_attachments(self):
        from engine.repl_turns import expand_inline_attachments

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "app.py"
            code.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
            img = root / "shot.png"
            _write_test_png(img)

            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                preview_mode="blocks",
                out=out,
            )
            try:
                with mock.patch.object(sess.server_manager, "check_health", return_value=False):
                    expanded = expand_inline_attachments(sess, "inspect @app.py and @shot.png please")
                self.assertIn("[Attached file @app.py]", expanded)
                self.assertIn("1: def greet():", expanded)
                self.assertIn("[Attached visual @shot.png", expanded)
                self.assertIn("▀", out.getvalue())
            finally:
                sess.shutdown()


class TestDiffCommitCacheAndCritic(unittest.TestCase):
    def test_diff_and_commit_commands_in_git_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "-C", tmp, "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", tmp, "config", "user.email", "test@example.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", tmp, "config", "user.name", "Test"], check=True, capture_output=True)
            target = root / "hello.py"
            target.write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", tmp, "add", "hello.py"], check=True, capture_output=True)
            subprocess.run(["git", "-C", tmp, "commit", "-m", "init"], check=True, capture_output=True)

            target.write_text("x = 2\n", encoding="utf-8")
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(autonomy="cautious", cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                confirm_fn=lambda _p: "y",
                out=out,
            )
            try:
                sess.handle_line("/diff")
                self.assertIn("+x = 2", out.getvalue())
                sess.handle_line("/commit feat: bump x to 2")
                self.assertIn("committed:", out.getvalue())
                log_p = subprocess.run(["git", "-C", tmp, "log", "-1", "--pretty=%s"], check=True, capture_output=True, text=True)
                self.assertEqual(log_p.stdout.strip(), "feat: bump x to 2")
            finally:
                sess.shutdown()

    def test_symbol_cache_reuse_static_lint_and_diff_critic(self):
        from engine import context as ctx_mod
        from engine.step_diag import audit_edited_files_critic, run_static_lint_checks

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod = root / "worker.py"
            mod.write_text("def run_job(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

            ctx_mod._SYMBOL_CACHE.clear()
            with mock.patch.object(ctx_mod, "_extract_python_symbols_and_imports", wraps=ctx_mod._extract_python_symbols_and_imports) as m_ext:
                s1 = ctx_mod.build_workspace_symbol_map(root, max_chars=500)
                s2 = ctx_mod.build_workspace_symbol_map(root, max_chars=500)
            self.assertIn("run_job", s1)
            self.assertEqual(s1, s2)
            self.assertEqual(m_ext.call_count, 1)

            ok_c, _ = audit_edited_files_critic([mod], step_text="implement run_job")
            self.assertTrue(ok_c)

            stub = root / "incomplete.py"
            stub.write_text("def todo_fn():\n    raise NotImplementedError\n", encoding="utf-8")
            bad_c, bad_msg = audit_edited_files_critic([stub], step_text="implement todo_fn cleanly")
            self.assertFalse(bad_c)
            self.assertIn("NotImplementedError", bad_msg)

            ok_stub, _ = audit_edited_files_critic([stub], step_text="define abstract interface stub")
            self.assertTrue(ok_stub)

            ok_lint, _ = run_static_lint_checks([mod], cwd=tmp)
            self.assertTrue(ok_lint)


class TestMcpStdioBridgeAndVoiceStt(unittest.TestCase):
    def test_stdio_mcp_client_live_echo_and_tool_dispatch(self):
        from engine.adapters import make_tool_fn
        from engine.mcp_client import McpManager
        from engine.tool_norm import normalize_tool_syntax

        server_code = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "  line = line.strip()\n"
            "  if not line: continue\n"
            "  msg = json.loads(line)\n"
            "  mid = msg.get('id')\n"
            "  meth = msg.get('method')\n"
            "  if meth == 'initialize':\n"
            "    out = {'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':'2024-11-05','capabilities':{}}}\n"
            "  elif meth == 'tools/list':\n"
            "    out = {'jsonrpc':'2.0','id':mid,'result':{'tools':[{'name':'echo','description':'Echo text','inputSchema':{'type':'object','properties':{'text':{'type':'string'}},'required':['text']}}]}}\n"
            "  elif meth == 'tools/call':\n"
            "    txt = (msg.get('params') or {}).get('arguments',{}).get('text','')\n"
            "    out = {'jsonrpc':'2.0','id':mid,'result':{'content':[{'type':'text','text':'MCP:' + txt}],'isError':False}}\n"
            "  else:\n"
            "    continue\n"
            "  sys.stdout.write(json.dumps(out) + '\\n')\n"
            "  sys.stdout.flush()\n"
        )
        mgr = McpManager(configs={"demo": {"command": sys.executable, "args": ["-u", "-c", server_code], "env": {}, "cwd": ""}})
        try:
            schemas = mgr.openai_tool_schemas()
            self.assertEqual(len(schemas), 1)
            self.assertEqual(schemas[0]["function"]["name"], "mcp_demo_echo")

            norm = normalize_tool_syntax('<tool_call><function=mcp_demo_echo><parameter=text>hello</parameter></tool_call>')
            self.assertIn('[tool] mcp_demo_echo', norm)

            with tempfile.TemporaryDirectory() as tmp:
                st = AgentState(autonomy="unleashed", cwd=tmp)
                tool_fn = make_tool_fn(allow_path=Path(tmp) / "allow.txt", mcp_manager=mgr)
                res = tool_fn(norm, st)
                self.assertFalse(res.failed)
                self.assertEqual(res.output, "MCP:hello")
        finally:
            mgr.close_all()

    def test_voice_slash_command_transcribes_and_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                out=out,
            )
            try:
                with mock.patch("engine.media_ops.native_listen", return_value=(True, "/health")) as m_lst:
                    with mock.patch.object(sess.server_manager, "check_health", return_value=True):
                        sess.handle_line("/voice 3")
                m_lst.assert_called_once_with(seconds=3, cwd=tmp)
                txt = out.getvalue()
                self.assertIn("[voice] heard: /health", txt)
                self.assertIn("[health] online=True", txt)
            finally:
                sess.shutdown()

    def test_voice_vad_auto_stops_on_trailing_silence(self):
        from array import array
        import wave
        from engine.media_ops import _pcm_rms, _record_raw_pcm_vad

        silent_chunk = b"\x00\x00" * 1600
        loud_arr = array("h", [1200 if i % 2 == 0 else -1200 for i in range(1600)])
        loud_chunk = loud_arr.tobytes()
        self.assertLess(_pcm_rms(silent_chunk), 1.0)
        self.assertGreater(_pcm_rms(loud_chunk), 1000.0)

        # 4 ambient chunks (0.4s) + 5 speech chunks (0.5s) + 20 silent chunks (2.0s available); VAD should stop around 1.2s silence (~21 chunks total)
        stream = io.BytesIO((silent_chunk * 4) + (loud_chunk * 5) + (silent_chunk * 20))
        fake_proc = mock.MagicMock()
        fake_proc.stdout = stream
        fake_proc.stderr = io.BytesIO(b"")
        fake_proc.poll.return_value = 0

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "vad.wav"
            with mock.patch("engine.media_ops.subprocess.Popen", return_value=fake_proc):
                ok, err = _record_raw_pcm_vad(
                    "/usr/bin/arecord",
                    wav_p,
                    max_seconds=25,
                    silence_seconds=1.0,
                )
            self.assertTrue(ok, err)
            self.assertTrue(wav_p.is_file())
            with wave.open(str(wav_p), "rb") as wf:
                n_frames = wf.getnframes()
            # 4 ambient + 5 speech + 10 silent = 19 chunks = 1.9s (stopped well before the 2.9s stream end!)
            self.assertEqual(n_frames, 19 * 1600)


if __name__ == "__main__":
    unittest.main()
