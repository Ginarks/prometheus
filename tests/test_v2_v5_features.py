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
                with (
                    mock.patch("engine.media_ops.native_listen", return_value=(True, "/health")) as m_lst,
                    mock.patch("engine.media_ops._termux_stt_available", return_value=(True, "")),
                ):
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


class TestVimShortcutsAndGranularSettings(unittest.TestCase):
    def test_vim_modal_editing_leader_shortcuts_and_bracketed_paste(self):
        from ui.async_term import AsyncTerminal

        in_buf = io.StringIO()
        out_buf = io.StringIO()
        term = AsyncTerminal(in_stream=in_buf, out_stream=out_buf, keymap="vim")

        # Insert [I] -> type prompt, edit with Ctrl+W / Ctrl+K / Ctrl+Y / Ctrl+U
        term.feed_text("one two three")
        term.feed_text("\x17")  # Ctrl+W deletes 'three'
        self.assertEqual(term.current_buffer, "one two ")
        term.feed_text("\x01\x0b")  # Ctrl+A + Ctrl+K
        self.assertEqual(term.current_buffer, "")
        term.feed_text("\x19")  # Ctrl+Y yank back
        self.assertEqual(term.current_buffer, "one two ")
        term.feed_text("\x15")  # Ctrl+U clear

        # Esc enters Normal [N]: arbitrary typing keys do NOT type into prompts/commands; ':' enters [CMD], '/' enters [FIND]
        term.feed_text("\x1b")
        self.assertEqual(term.vim_state, "normal")
        term.feed_text("xyz")
        self.assertEqual(term.current_buffer, "")
        term.feed_text(":")
        self.assertEqual(term.vim_state, "command")
        self.assertEqual(term.current_buffer, ":")
        self.assertEqual(term.feed_text("help\r"), ["/help"])
        self.assertEqual(term.vim_state, "normal")

        # '/' enters [FIND] and Esc cancels back cleanly to Normal [N]; Space/comma leaders dispatch cleanly; 'i' enters [I]
        term.feed_text("/")
        self.assertEqual(term.vim_state, "search")
        self.assertEqual(term.current_buffer, "/")
        term.feed_text("\x1b")
        self.assertEqual(term.vim_state, "normal")
        self.assertEqual(term.current_buffer, "")
        self.assertEqual(term.feed_text(" s"), ["/status"])
        self.assertEqual(term.feed_text(",d"), ["/diff"])
        term.feed_text("i")
        self.assertEqual(term.vim_state, "insert")

        # Bracketed paste preserves multi-line code intact in Insert buffer until Enter
        pasted = "\x1b[200~def f():\n    return 42\x1b[201~"
        self.assertEqual(term.feed_text(pasted), [])
        self.assertIn("def f():\n    return 42", term.current_buffer)
        self.assertEqual(term.feed_text("\r"), ["def f():\n    return 42"])

    def test_granular_settings_shortcuts_and_live_propagation(self):
        from core.settings import load_settings

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "settings.json"
            out = io.StringIO()
            term_out = io.StringIO()
            from ui.async_term import AsyncTerminal

            term = AsyncTerminal(in_stream=io.StringIO(), out_stream=term_out, history_path=root / "h.txt")
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                settings_path=cfg_path,
                persist_settings=True,
                async_term=term,
                out=out,
            )
            try:
                # Direct /settings <alias|key> <val> without 'set', plus bool toggle
                sess.handle_line("/settings timeout 90")
                sess.handle_line("/settings silence 1.8")
                sess.handle_line("/settings cols 80")
                sess.handle_line("/settings max_subturns 14")
                sess.handle_line("/settings critic off")
                sess.handle_line("/settings voice_vad")  # toggles True -> False
                sess.handle_line("/vim on")
                sess.handle_line("/settings voice")  # group filter renders cleanly

                self.assertEqual(sess.chat_timeout, 90.0)
                self.assertEqual(sess.voice_silence_sec, 1.8)
                self.assertEqual(sess.preview_max_cols, 80)
                self.assertEqual(sess.max_subturns, 14)
                self.assertEqual(sess.executor.max_subturns, 14)
                self.assertFalse(sess.diff_critic)
                self.assertFalse(sess.executor.enable_diff_critic)
                self.assertFalse(sess.voice_vad)
                self.assertEqual(sess.keymap, "vim")
                self.assertEqual(term.edit_mode, "vim")

                # Persisted on disk automatically
                disk = load_settings(cfg_path)
                self.assertEqual(disk["chat_timeout"], 90.0)
                self.assertEqual(disk["voice_silence_sec"], 1.8)
                self.assertEqual(disk["keymap"], "vim")
                self.assertFalse(disk["diff_critic"])

                # 1-letter lazy slash aliases (/s -> /status, /m best -> /model best)
                sess.handle_line("/s")
                self.assertIn("Plan:", term_out.getvalue())
                sess.handle_line("/m best 2")
                self.assertEqual(sess.route_mode, "xl")
                self.assertEqual(sess.state.manual_ttl, 2)
                self.assertFalse(sess._is_immediate_async_cmd("/commit msg"))
                self.assertTrue(sess._is_immediate_async_cmd("/s"))
            finally:
                sess.shutdown()

    def test_config_precedence_extra_tools_split_and_ux_cleanups(self):
        from core.settings import default_settings
        from engine.chat_client import CHAT_TOOL_SCHEMAS, CORE_CHAT_TOOL_SCHEMAS

        self.assertLess(len(CORE_CHAT_TOOL_SCHEMAS), len(CHAT_TOOL_SCHEMAS))
        core_names = {s["function"]["name"] for s in CORE_CHAT_TOOL_SCHEMAS}
        full_names = {s["function"]["name"] for s in CHAT_TOOL_SCHEMAS}
        self.assertIn("gen_img", core_names)
        self.assertIn("preview", core_names)
        self.assertIn("lookup", full_names)
        self.assertNotIn("lookup", core_names)

        with mock.patch.dict(os.environ, {"GIN_CHAT_TIMEOUT": "77", "GIN_MAX_SUBTURNS": "15", "GIN_EXTRA_TOOLS": "0"}, clear=False):
            defs = default_settings()
            self.assertEqual(defs["chat_timeout"], 77.0)
            self.assertEqual(defs["max_subturns"], 15)
            self.assertFalse(defs["extra_tools"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                out=out,
            )
            try:
                self.assertEqual(sess.paths.settings_path, root / "settings.json")
                self.assertFalse(sess.handle_line("/q"))
                old_id = sess.session_id
                self.assertTrue(sess.handle_line("/new"))
                self.assertNotEqual(sess.session_id, old_id)
                self.assertTrue(sess.handle_line("/clear"))
                self.assertTrue(sess.handle_line("/bg status"))
                self.assertIn("bg:", out.getvalue())
                sess.handle_line("/settings extra_tools on")
                self.assertTrue(sess.extra_tools)
            finally:
                sess.shutdown()

    def test_command_registry_help_brackets_tab_completion_and_resume_help(self):
        from rich.console import Console
        from engine.cmd_registry import SLASH_COMMANDS, complete_slash_line
        from core.sessions import save_chat_session
        from ui.tui import build_help_panel

        # 1. Rich /help preserves literal [brackets] and fits crisply on 1 screen
        con = Console(width=95, record=True)
        con.print(build_help_panel())
        help_txt = con.export_text()
        for needle in ("[goal]", "[loop]", "[bwrap|off]", "[grp|key val]", "[id|latest|?]", "─ Plan & Exec ─"):
            self.assertIn(needle, help_txt)
        self.assertLessEqual(len(help_txt.splitlines()), 32)

        # 2. Autocomplete keeps essential commands and hides noisy synonyms
        for essential in ("/plan", "/exec", "/cancel", "/stop", "/settings", "/preview", "/auto-test", "/img", "/3d", "/see", "/open", "/doctor", "/setup", "/model", "/fast", "/caveman", "/best", "/auto"):
            self.assertIn(essential, SLASH_COMMANDS)
        for noisy in ("/keymap", "/reset", "/history", "/thoughts", "/verbose", "/attach"):
            self.assertNotIn(noisy, SLASH_COMMANDS)

        # 3. 3-token Tab completion on /settings <key|alias> <value> & dynamic /resume IDs
        self.assertEqual(complete_slash_line("/settings keymap "), ["standard", "vim"])
        self.assertEqual(complete_slash_line("/settings vim s"), ["standard"])
        self.assertEqual(complete_slash_line("/settings compute c"), ["cpu", "cpu-only"])
        self.assertIn("20261218-demo", complete_slash_line("/resume ", resume_ids=("20261218-demo",)))

        # 4. /resume ? and /resume list show saved sessions instead of looking up literal '?'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "sessions"
            save_chat_session(
                "20261218-abc",
                [{"role": "user", "content": "hello resume help"}],
                sessions_dir=sdir,
                cwd=tmp,
            )
            out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                sessions_dir=sdir,
                out=out,
            )
            try:
                sess.handle_line("/resume ?")
                rendered = out.getvalue()
                self.assertIn("20261218-abc", rendered)
                self.assertNotIn("no matching saved session", rendered)
            finally:
                sess.shutdown()

    def test_static_ui_indicators_and_live_asset_stage_progress(self):
        import threading
        from rich.console import Console
        from core.config import load_runtime_config
        from engine.asset_ops import native_gen_3d
        from engine.worker import TaskWorker
        from ui.tui import build_welcome_panel

        # 1. Static welcome badges reflect 2D/3D/voice/sandbox/auto-test/keys
        with mock.patch.dict(
            os.environ,
            {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "hy3d {image} {out}"},
            clear=False,
        ):
            con = Console(width=105, record=True)
            con.print(
                build_welcome_panel(
                    AgentState(cwd="/tmp", autonomy="autonomous"),
                    load_runtime_config(),
                    server_online=True,
                    preview_proto="kitty",
                    sandbox_on=True,
                    auto_test=True,
                    keymap="vim",
                    mcp_count=2,
                )
            )
            welcome_txt = con.export_text()
            for needle in ("2D ready", "3D hunyuan3d", "bwrap", "test:on", "keys: vim", "mcp:2"):
                self.assertIn(needle, welcome_txt)

        # 2. TaskWorker stage + elapsed snapshot + dock indicators & sandbox=="off" guard
        w = TaskWorker()
        entered = threading.Event()
        release = threading.Event()

        def _hold(ev: threading.Event) -> None:
            entered.set()
            release.wait(timeout=2.0)

        w.submit("3d", _hold)
        self.assertTrue(entered.wait(timeout=1.0))
        w.set_stage("mesh+paint")
        w.submit("chat", lambda _e: None)  # queued
        lbl, stg, elapsed_s, qn = w.status_snapshot()
        self.assertEqual((lbl, stg, qn), ("3d", "mesh+paint", 1))
        self.assertGreaterEqual(elapsed_s, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess = ReplSession(
                state=AgentState(cwd=tmp, sandbox="off", auto_test=False, prefer_device="gpu"),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                worker=w,
                out=io.StringIO(),
            )
            try:
                dock_off = sess.build_dock_status(120)
                self.assertIn("[*] 3d:mesh+paint", dock_off)
                self.assertIn("+1q", dock_off)
                self.assertIn("[gpu]", dock_off)
                self.assertNotIn("bwrap", dock_off)

                sess.state.sandbox = "bwrap"
                sess.state.auto_test = True
                sess._dock_cache_ts = 0.0
                dock_on = sess.build_dock_status(120)
                self.assertIn("bwrap+test", dock_on)
                self.assertIn("[3d:mesh+paint]", sess.build_prompt())
            finally:
                release.set()
                w.stop()

        # 3. native_gen_3d emits clear stage milestones in order
        stages: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            out_glb = Path(tmp) / "m.glb"

            def fake_run(argv, **kwargs):
                joined = " ".join(argv)
                if "sd" in joined:
                    out_glb.with_suffix(".concept.png").write_bytes(b"png")
                else:
                    out_glb.write_bytes(b"glb")
                    out_glb.with_suffix(".preview.png").write_bytes(b"prev")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd {prompt} {out}", "GIN_3D_CMD": "hy3d {image} {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    res = native_gen_3d(
                        f"chest | {out_glb}",
                        cwd=tmp,
                        on_progress=stages.append,
                    )
            self.assertIn("[3d] generated", res)
            self.assertEqual(stages, ["concept", "concept ready", "mesh+paint"])

    def test_space_leader_alt_v_path_completion_pinned_header_and_visual_at_quote(self):
        from engine.cmd_registry import complete_slash_line
        from engine.repl_turns import expand_inline_attachments
        from ui.async_term import AsyncTerminal

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("x", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text("line1\nline2_target\nline3_end\nline4\n", encoding="utf-8")
            (root / "README.md").write_text("hello", encoding="utf-8")

            # 1. @path and path-arg Tab completion (no trailing space on dirs, ignores .git)
            self.assertEqual(complete_slash_line("fix @sr", cwd=tmp), ["@src/"])
            self.assertEqual(complete_slash_line("fix @src/a", cwd=tmp), ["@src/app.py"])
            self.assertNotIn(".git/", complete_slash_line("/cwd ", cwd=tmp))
            self.assertEqual(complete_slash_line("/cwd sr", cwd=tmp), ["src/"])
            self.assertIn("src/", complete_slash_line("/view ", cwd=tmp))

            # 2. Live Tab inside AsyncTerminal: dir does NOT add trailing space, file DOES add trailing space
            out_buf = io.StringIO()
            term = AsyncTerminal(
                in_stream=io.StringIO(),
                out_stream=out_buf,
                keymap="vim",
                cwd_fn=lambda: tmp,
                header_line_fn=lambda cols: "prometheus v5.2 ● | vim",
                history_path=root / "hist.txt",
            )
            term._get_term_size = lambda: (90, 24)  # type: ignore[method-assign]
            term._active = True
            with term._io_lock:
                term._setup_dock_locked(clear_screen=True)
            self.assertEqual(term._feed_top, 2)
            rendered = out_buf.getvalue()
            self.assertIn("\x1b[2;22r", rendered)
            self.assertIn("\x1b[1;1H", rendered)
            self.assertIn("prometheus v5.2", rendered)

            term.feed_text("explain @sr\t")
            self.assertEqual(term.current_buffer, "explain @src/")
            term.feed_text("a\t")
            self.assertEqual(term.current_buffer, "explain @src/app.py ")
            term.feed_text("\x15")  # clear line in insert

            # 3. Space leader + ',' fallback + Alt+V direct voice
            term.feed_text("\x1b")
            self.assertEqual(term.vim_state, "normal")
            self.assertEqual(term.feed_text(" v"), ["/voice"])
            term.feed_text("\x1b")
            self.assertEqual(term.feed_text(" s"), ["/status"])
            self.assertEqual(term.feed_text("\x1bv"), ["/voice"])  # Alt+V works directly

            # 4. Scrollback + Visual mode ('V' linewise & 'v' charwise) quoting @chat & /view file lines
            term.write_above_prompt("first output row")
            term.write_above_prompt("second bug row")
            term.write_above_prompt("third context row")
            term.feed_text("\x1b")
            term.feed_text("V")  # enter visual_line on last line (#3)
            self.assertEqual(term.vim_state, "visual_line")
            term.feed_text("k")  # select lines 2..3
            term.feed_text("\r")  # Enter attaches @chat#L2-3 + returns to Insert mode!
            self.assertEqual(term.vim_state, "insert")
            self.assertTrue(term.current_buffer.startswith("@chat#L2-3 "))
            term.feed_text("\x15")

            # Charwise Visual yank on loaded /view file + Enter attach -> expand_inline_attachments resolves both!
            sess_out = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                async_term=term,
                out=sess_out,
            )
            try:
                sess.handle_line("/view src/app.py")
                self.assertEqual(term.vim_state, "normal")  # Starts in Normal (no immediate selection!)
                term.feed_text("j")  # navigate down in Normal before selecting
                self.assertEqual(term.vim_state, "normal")
                term.feed_text("Vj\r")  # start visual_line on line 2 -> extend to line 3 -> Enter @quote!
                self.assertEqual(term.vim_state, "insert")
                self.assertEqual(term.current_buffer, "@src/app.py#L2-3 ")

                expanded = expand_inline_attachments(sess, "why does @src/app.py#L2-3 match @chat#L2-3?")
                self.assertIn("[Attached file @src/app.py#L2-3]", expanded)
                self.assertIn("2: line2_target", expanded)
                self.assertIn("3: line3_end", expanded)
                self.assertNotIn("1: line1", expanded)
                self.assertIn("[Attached conversation @chat#L2-3]", expanded)
                self.assertIn("2: second bug row", expanded)
            finally:
                sess.shutdown()

    def test_3d_hq_flags_and_auto_critique(self):
        from engine.asset_ops import native_gen_3d

        seen_argvs: list[list[str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            out_glb = Path(tmp) / "hq_chest.glb"

            def fake_run(argv, **kwargs):
                seen_argvs.append(list(argv))
                if any("sd-cli" in a or "sd" == a for a in argv):
                    out_glb.with_suffix(".concept.png").write_bytes(b"png")
                else:
                    out_glb.write_bytes(b"glb")
                    out_glb.with_suffix(".preview.png").write_bytes(b"prev")
                return mock.Mock(returncode=0, stdout="", stderr="")

            fake_mgr = mock.Mock()
            fake_mgr.base_url = "http://127.0.0.1:8080"
            fake_mgr.check_health.return_value = True
            fake_mgr._proc = None

            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    with mock.patch("engine.media_ops.native_see", return_value="- Silhouette: crisp; Surface: matte wood"):
                        res = native_gen_3d(
                            f"wooden chest | {out_glb} | hq | critique",
                            cwd=tmp,
                            server_manager=fake_mgr,
                            state=AgentState(cwd=tmp),
                        )
            self.assertIn("[3d] generated", res)
            self.assertIn("[3d-critique] - Silhouette: crisp", res)
            hy_argv = [a for a in seen_argvs if any("hunyuan3d_cli.py" in tok for tok in a)][0]
            self.assertIn("--res", hy_argv)
            self.assertIn("512", hy_argv)
            self.assertIn("--steps", hy_argv)
            self.assertIn("36", hy_argv)
            self.assertIn("--faces", hy_argv)
            self.assertIn("50000", hy_argv)

    def test_planner_bold_and_heading_step_parsing(self):
        from engine.cli_helpers import parse_plan_steps

        raw = (
            "CONTRACT: game_engine exposes GameEngine\n"
            "### Step 1: Write game_engine.py\n"
            "**2. Build server.py** using stdlib http.server\n"
            "- **3.** Add tests/test_game.py\n"
        )
        steps = parse_plan_steps(raw)
        self.assertEqual(len(steps), 3)
        self.assertTrue(steps[0].startswith("Write game_engine.py"))
        self.assertIn("Build server.py", steps[1])

    def test_3d_subcommands_and_concept_prompt_pbr(self):
        from engine.asset_ops import _format_concept_prompt
        from engine.cmd_registry import complete_slash_line

        opts = complete_slash_line("/3d ")
        self.assertIn("hq", opts)
        self.assertIn("critique", opts)
        self.assertIn("blender:", opts)

        enriched = _format_concept_prompt("pirate galleon")
        self.assertIn("crisp PBR surface detail", enriched)
        self.assertIn("plain solid white background", enriched)
        custom = _format_concept_prompt("oak barrel, studio lighting")
        self.assertEqual(custom, "oak barrel, studio lighting")

    def test_run_shell_native_does_not_hang_on_background_child(self):
        import time as _time
        from engine.adapters import _run_shell_native

        t0 = _time.monotonic()
        out = _run_shell_native("python3 -c 'import time; time.sleep(0.5)' & echo immediate-done", timeout=5)
        elapsed = _time.monotonic() - t0
        self.assertIn("immediate-done", out)
        self.assertLess(elapsed, 0.45)

    def test_planner_prompt_has_webgl_visual_defaults(self):
        from engine.cli_helpers import CHAT_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT

        self.assertIn("importmap", PLANNER_SYSTEM_PROMPT)
        self.assertIn("Box3", PLANNER_SYSTEM_PROMPT)
        self.assertIn("ACESFilmicToneMapping", CHAT_SYSTEM_PROMPT)
        self.assertIn("snap", CHAT_SYSTEM_PROMPT)

    def test_grep_bre_alternation_and_read_start_end_forms(self):
        from engine.fs_ops import native_grep, native_read

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.js"
            p.write_text("line1\nconst boat = 1;\nconst chest = 2;\nline4\n", encoding="utf-8")
            hits = native_grep(r'-in "boat\|chest" sample.js', cwd=tmp)
            self.assertIn("sample.js:2:", hits)
            self.assertIn("sample.js:3:", hits)

            sliced = native_read("sample.js start 2 end 3", cwd=tmp)
            self.assertIn("2: const boat = 1;", sliced)
            self.assertIn("3: const chest = 2;", sliced)
            self.assertNotIn("4: line4", sliced)

            dash_sliced = native_read("sample.js 2-3", cwd=tmp)
            self.assertIn("2: const boat = 1;", dash_sliced)
            self.assertIn("3: const chest = 2;", dash_sliced)

    def test_cli_prompt_flag_and_native_snap_dispatch(self):
        import cli
        from engine.adapters import make_tool_fn
        from engine.tool_norm import normalize_tool_syntax

        args = cli._build_arg_parser().parse_args(["--cwd", "/tmp", "-p", "build harbor", "--exec-plan"])
        self.assertEqual(args.prompt, "build harbor")
        self.assertTrue(args.exec_plan)

        norm = normalize_tool_syntax('<tool_call>{"name": "snap", "arguments": {"url": "http://127.0.0.1:8099", "out": "assets/view.png"}}</tool_call>')
        self.assertEqual(norm.strip(), "[tool] snap http://127.0.0.1:8099 | assets/view.png")

        with tempfile.TemporaryDirectory() as tmp:
            st = AgentState(cwd=tmp, autonomy="autonomous")
            tool_fn = make_tool_fn()
            out_png = Path(tmp) / "assets" / "view.png"

            def fake_chrome(argv, capture_output=True, text=True, timeout=30):
                out_png.parent.mkdir(parents=True, exist_ok=True)
                out_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch("engine.asset_ops.shutil.which", return_value="/usr/bin/chromium"),
                mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_chrome) as m_run,
            ):
                res = tool_fn("[tool] snap http://127.0.0.1:8099/ | assets/view.png | 800x600", st)
            self.assertIsNotNone(res)
            self.assertFalse(res.failed)
            self.assertIn("[snap] captured", res.output)
            self.assertIn("[tool] see", res.output)
            argv = m_run.call_args.args[0]
            self.assertIn("--window-size=800,600", argv)
            self.assertIn("--enable-unsafe-swiftshader", argv)
            self.assertIn("--enable-webgl", argv)

    def test_deadline_polish_loop_and_exec_options(self):
        import time as _time
        from core.state import default_plan, save_plan
        from engine.cli_helpers import parse_deadline_spec, parse_exec_args, parse_exec_options
        from engine.executor import RunResult
        from engine.repl_turns import run_polish_loop

        ts_m, err_m = parse_deadline_spec("30m", now_ts=1000.0)
        self.assertIsNone(err_m)
        self.assertAlmostEqual(ts_m, 2800.0, places=2)

        ts_hm, err_hm = parse_deadline_spec("23:59", now_ts=1700000000.0)
        self.assertIsNone(err_hm)
        self.assertGreater(ts_hm, 1700000000.0)

        ud, lim, dts, o_err = parse_exec_options("--for 15m 10", now_ts=500.0)
        self.assertIsNone(o_err)
        self.assertTrue(ud)
        self.assertEqual(lim, 10)
        self.assertAlmostEqual(dts, 1400.0, places=2)

        ud_old, lim_old, err_old = parse_exec_args("loop --max-cycles 7")
        self.assertIsNone(err_old)
        self.assertTrue(ud_old)
        self.assertEqual(lim_old, 7)

        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            p = default_plan("Build demo", ["Write demo.py"])
            p["status"] = "done"
            p["steps"][0]["status"] = "done"
            save_plan(p, plan_path)

            calls = {"review": 0, "exec": 0}
            printed: list[str] = []

            def fake_chat(msgs, dec):
                calls["review"] += 1
                if calls["review"] == 1:
                    return ("1. Add unit test for edge case in demo.py", "stop")
                return ("SATISFIED: tests green and code clean", "stop")

            class _FakeExec:
                def run_until_done(self, state, plan, **kw):
                    calls["exec"] += 1
                    for st in plan["steps"]:
                        st["status"] = "done"
                    plan["status"] = "done"
                    save_plan(plan, plan_path)
                    return RunResult(
                        plan_status="done",
                        completed_steps=len(plan["steps"]),
                        total_steps=len(plan["steps"]),
                    )

            fake_session = mock.Mock(
                plan_path=plan_path,
                state=AgentState(cwd=tmp, autonomy="autonomous"),
                route_mode="auto",
                chat_fn=fake_chat,
                executor=_FakeExec(),
                loop_backoff_seconds=0.0,
                overnight_summary_path=Path(tmp) / "summary.md",
                _println=printed.append,
                worker=mock.Mock(cancel_event=mock.Mock(is_set=lambda: False)),
                router=mock.Mock(route=lambda *a, **k: mock.Mock(tier="q4", model="m")),
                async_term=None,
                ui=mock.Mock(is_interactive=False),
            )
            rounds = run_polish_loop(fake_session, deadline_ts=_time.time() + 120.0, max_rounds=4)
            self.assertEqual(rounds, 1)
            self.assertEqual(calls["review"], 2)
            self.assertEqual(calls["exec"], 1)
            # Expired deadline should run 0 rounds
            rounds_exp = run_polish_loop(fake_session, deadline_ts=_time.time() - 5.0, max_rounds=4)
            self.assertEqual(rounds_exp, 0)

    def test_anim_glb_dispatch_gen3d_anim_option_and_autocomplete(self):
        from engine.adapters import make_tool_fn
        from engine.asset_ops import _parse_asset_spec
        from engine.cmd_registry import complete_slash_line
        from engine.tool_norm import normalize_tool_syntax

        self.assertIn("--for", complete_slash_line("/exec "))
        self.assertIn("--deadline", complete_slash_line("/exec "))
        self.assertIn("anim:bob", complete_slash_line("/3d "))
        self.assertIn("anim:spin", complete_slash_line("/3d "))

        with tempfile.TemporaryDirectory() as _t_glb:
            _, _, opts = _parse_asset_spec(
                "treasure chest | assets/chest.glb | anim:hover | hq",
                default_ext=".glb",
                default_prefix="m",
                cwd=_t_glb,
            )
        self.assertEqual(opts["anim"], "hover")
        self.assertTrue(opts["hq"])

        norm = normalize_tool_syntax('<tool_call>{"name": "anim_glb", "arguments": {"in_path": "chest.glb", "preset": "spin", "out": "chest_spin.glb"}}</tool_call>')
        self.assertEqual(norm.strip(), "[tool] anim_glb chest.glb | spin | chest_spin.glb")

        with tempfile.TemporaryDirectory() as tmp:
            in_glb = Path(tmp) / "chest.glb"
            out_glb = Path(tmp) / "chest_spin.glb"
            in_glb.write_bytes(b"glTF" + b"\x00" * 32)
            st = AgentState(cwd=tmp, autonomy="autonomous")
            tool_fn = make_tool_fn()

            def fake_bpy(argv, capture_output=True, text=True, timeout=90):
                out_glb.write_bytes(b"glTF" + b"\x01" * 48)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch("engine.asset_ops.shutil.which", return_value="/usr/bin/blender"),
                mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_bpy) as m_bpy,
            ):
                res = tool_fn("[tool] anim_glb chest.glb | spin | chest_spin.glb", st)
            self.assertIsNotNone(res)
            self.assertFalse(res.failed)
            self.assertIn("Anim_spin", res.output)
            self.assertIn("THREE.AnimationMixer", res.output)
            self.assertEqual(m_bpy.call_args.args[0][-1], "spin")

    def test_web_visual_gate_enforces_snap_on_final_step_and_plan_helper(self):
        from core.state import AgentState, default_plan
        from engine.executor import StepExecutor, ToolExecution
        from engine.repl_turns import _ensure_web_snap_step, _strip_non_web_snap_steps

        planned = _ensure_web_snap_step(
            ["Write index.html", "Write js/main.js"],
            "Build an interactive Three.js 3D floating island diorama",
        )
        self.assertEqual(len(planned), 3)
        self.assertIn("[tool] snap", planned[-1])

        already = _ensure_web_snap_step(
            ["Write index.html", "Serve over HTTP and run [tool] snap + [tool] see"],
            "Build an interactive Three.js 3D floating island diorama",
        )
        self.assertEqual(len(already), 2)

        stripped = _strip_non_web_snap_steps(
            [
                "Implement graph.py",
                "Run inline python3 smoke checks, then complete mandatory HTTP [tool] snap and [tool] see verification.",
                "Serve locally over HTTP, run `[tool] snap http://127.0.0.1:8000` and `[tool] see`.",
            ],
            "Build TaskFlow Python CLI package",
        )
        self.assertEqual(stripped, ["Implement graph.py", "Run inline python3 smoke checks."])

        # Web goal preserves snap steps cleanly
        kept_web = _strip_non_web_snap_steps(
            ["Write index.html", "Serve locally and run `[tool] snap http://127.0.0.1:8000`"],
            "Build an interactive Three.js web scene",
        )
        self.assertEqual(len(kept_web), 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "index.html").write_text("<html><body><canvas></canvas></body></html>", encoding="utf-8")
            st = AgentState(cwd=tmp, autonomy="autonomous")
            plan = default_plan("Build web diorama", ["Verify live diorama"])
            step = plan["steps"][0]

            # 1st completion try without running snap fails the final web gate; 2nd runs [tool] snap; 3rd passes
            replies = iter(
                [
                    ("[tool] run echo smoke ok", "stop"),
                    ("All done without snap.", "stop"),
                    ("[tool] snap http://127.0.0.1:8100/ | assets/live_snap.png", "stop"),
                    ("Live snap captured and non-blank.", "stop"),
                ]
            )

            def fake_tool(reply_txt: str, _st: AgentState) -> ToolExecution | None:
                if "[tool] snap" in reply_txt:
                    return ToolExecution(output="[snap] captured assets/live_snap.png (150000B)", failed=False)
                if "[tool] run" in reply_txt:
                    return ToolExecution(output="smoke ok", failed=False)
                return None

            ex = StepExecutor(
                chat_fn=lambda _msgs, _dec: next(replies),
                tool_fn=fake_tool,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                update_state_md=False,
            )
            with mock.patch("engine.executor.shutil.which", return_value="/usr/bin/chromium"):
                res = ex.run_step(st, plan, step, is_final_step=True)
            self.assertEqual(res.status, "done")
            self.assertIn("web_snap_verified", plan.get("scratchpad") or [])

            # Editing an HTML/JS file invalidates web_snap_verified so another snap is needed before finish
            ok_before, _ = ex._check_web_visual_gate(step, plan, st, is_final_step=True, any_snap_done=False)
            self.assertTrue(ok_before)
            plan["scratchpad"] = [s for s in plan["scratchpad"] if s != "web_snap_verified"]
            with mock.patch("engine.executor.shutil.which", return_value="/usr/bin/chromium"):
                ok_after, msg = ex._check_web_visual_gate(step, plan, st, is_final_step=True, any_snap_done=False)
            self.assertFalse(ok_after)
            self.assertIn("[tool] snap", msg)

    def test_single_file_comma_rich_step_stays_atomic_and_replan_caps_two(self):
        from core.state import AgentState, default_plan
        from engine.plan_ops import step_needs_decomposition
        from engine.repl_turns import replan_from_blocker
        from engine.router import MODEL_XS, ModelRouter

        # Single-file step with many comma-separated features should NOT trigger recursive micro-splitting
        single_js = (
            "Write js/main.js: Three.js WebGLRenderer with preserveDrawingBuffer, ACESFilmicToneMapping, "
            "PCFSoftShadowMap, OrbitControls, sun lighting rig, fog, resize observer, and startLoop animator."
        )
        self.assertFalse(step_needs_decomposition({"instruction": single_js}))

        st = AgentState(cwd="/tmp", autonomy="autonomous")
        plan = default_plan("Build 3D scene", [single_js])

        class _FakeSession:
            route_mode = "auto"
            router = ModelRouter()
            out = io.StringIO()
            async_term = None

            @staticmethod
            def chat_fn(_msgs, _dec):
                return (
                    "1. Write core renderer setup in js/main.js\n"
                    "2. Add sun lights in js/main.js\n"
                    "3. Add resize handler in js/main.js\n"
                    "4. Add animation loop in js/main.js\n",
                    "stop",
                )

            def _println(self, _txt=""):
                pass

        capped = replan_from_blocker(_FakeSession(), plan, plan["steps"][0], st)
        self.assertIsNotNone(capped)
        assert capped is not None
        self.assertLessEqual(len(capped), 2)
        _ = MODEL_XS

        from engine.fs_ops import parse_edit_hunks, parse_write_or_append_block
        self.assertEqual(parse_write_or_append_block("[write] path=tools/make_shrine.py\nx = 1\nEND"), ("write", "tools/make_shrine.py", "x = 1"))
        self.assertEqual(parse_edit_hunks("[edit] file=js/main.js\n[find]\na\n[replace]\nb\nEND"), ("js/main.js", [("a", "b")]))

        # Depth >= 1 and single-file steps importing multiple helper modules must never split proactively
        self.assertFalse(
            step_needs_decomposition(
                {
                    "depth": 1,
                    "instruction": "Write js/main.js importing ./shrine.js and ./water.js and serve.py",
                }
            )
        )
        self.assertFalse(
            step_needs_decomposition(
                {
                    "depth": 0,
                    "instruction": "Write js/main.js importing ./shrine.js, ./water.js, and ./particles.js and wiring boot().",
                }
            )
        )
        from engine.adapters import normalize_tool_syntax
        from engine.executor import StepExecutor
        self.assertEqual(
            normalize_tool_syntax("[tool] snap, http://127.0.0.1:8100/ | assets/live.png"),
            "[tool] snap http://127.0.0.1:8100/ | assets/live.png",
        )
        self.assertEqual(StepExecutor(chat_fn=lambda m, d: ("", "stop"), tool_fn=lambda r, s: None).max_subturns, 14)

        from engine.fs_ops import _parse_read_arg
        self.assertEqual(_parse_read_arg("js/main.js start=210 end=260", None), ("js/main.js", 210, 260))

        # Tiny <10KB blank snap warns and does not satisfy web_snap_verified
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "blank.png"
            def _fake_blank(argv, capture_output=True, text=True, timeout=30):
                p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
                return mock.Mock(returncode=0, stdout="", stderr="")
            with (
                mock.patch("engine.asset_ops.shutil.which", return_value="/usr/bin/chromium"),
                mock.patch("engine.asset_ops.subprocess.run", side_effect=_fake_blank),
            ):
                from engine.asset_ops import native_snap
                blank_res = native_snap(f"http://127.0.0.1:8000/ | {p}", cwd=tmp)
            self.assertIn("warning: PNG is only", blank_res)
            self.assertIn("likely blank/covered canvas", blank_res)

        # 2D tile/skybox conditioning, style-respecting 3D concept prompt, and targeted node:preset anim_glb
        from engine.adapters import make_tool_fn
        from engine.asset_ops import _format_2d_prompt, _format_concept_prompt, _parse_asset_spec
        self.assertIn("seamless tileable repeating texture", _format_2d_prompt("cobblestone", "tile"))
        self.assertIn("equirectangular panorama", _format_2d_prompt("sunset clouds", "skybox"))
        self.assertEqual(_format_2d_prompt("mountain", ""), "mountain")
        self.assertIn("matching the requested art style", _format_concept_prompt("low poly fox"))
        self.assertNotIn("PBR surface detail", _format_concept_prompt("low poly fox"))
        with tempfile.TemporaryDirectory() as _t_tile:
            _, _, opts_tile = _parse_asset_spec("mossy brick | assets/brick.png | tile | 512x512", default_ext=".png", default_prefix="img", cwd=_t_tile)
        self.assertEqual(opts_tile["mode"], "tile")
        self.assertEqual((opts_tile["width"], opts_tile["height"]), (512, 512))

        with tempfile.TemporaryDirectory() as tmp:
            in_glb = Path(tmp) / "mill.glb"
            out_glb = Path(tmp) / "mill_anim.glb"
            in_glb.write_bytes(b"glTF" + b"\x00" * 32)
            st = AgentState(cwd=tmp, autonomy="autonomous")
            tool_fn = make_tool_fn()

            def _fake_multi_anim(argv, capture_output=True, text=True, timeout=90):
                out_glb.write_bytes(b"glTF" + b"\x01" * 48)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch("engine.asset_ops.shutil.which", return_value="/usr/bin/blender"),
                mock.patch("engine.asset_ops.subprocess.run", side_effect=_fake_multi_anim) as m_multi,
            ):
                res_m = tool_fn("[tool] anim_glb mill.glb | rotor:spin, base:hover | mill_anim.glb", st)
            self.assertIsNotNone(res_m)
            self.assertFalse(res_m.failed)
            self.assertEqual(m_multi.call_args.args[0][-1], "rotor:spin, base:hover")
            self.assertIn("rotor:spin, base:hover", res_m.output)

    def test_do_and_go_modifiers_at_expansion_and_reasoning_propagation(self):
        from cli import ReplSession
        from core.state import AgentState, default_plan, save_plan
        from engine.cli_helpers import parse_do_options
        from engine.executor import StepExecutor, ToolExecution

        goal, opts, err = parse_do_options("--for 20m --swarm --worktree --max-cycles 12 Build @app.py", now_ts=1000.0)
        self.assertIsNone(err)
        self.assertEqual(goal, "Build @app.py")
        self.assertTrue(opts["swarm"])
        self.assertTrue(opts["worktree"])
        self.assertEqual(opts["max_cycles"], 12)
        self.assertAlmostEqual(opts["deadline_ts"], 2200.0)

        # Prose containing flags or apostrophes after the goal start stays untouched
        raw_goal, opts2, err2 = parse_do_options("Fix user's CLI parser supporting --for flag")
        self.assertIsNone(err2)
        self.assertEqual(raw_goal, "Fix user's CLI parser supporting --for flag")
        self.assertFalse(opts2["swarm"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_py = root / "app.py"
            target_py.write_text("VALUE = 42\n", encoding="utf-8")
            out = io.StringIO()
            seen_planner_prompts: list[str] = []
            seen_decisions: list[Any] = []

            def _chat(msgs, decision):
                seen_decisions.append(decision)
                sys_txt = str(msgs[0].get("content") or "")
                if "PLANNER" in sys_txt:
                    seen_planner_prompts.append(str(msgs[1].get("content") or ""))
                    return ("1. Inspect and verify VALUE=42 in app.py.", "stop")
                if not any(m.get("role") == "tool" for m in msgs):
                    return ("[tool] run echo step-ok", "stop")
                return ("Step verified cleanly.", "stop")

            sess = ReplSession(
                state=AgentState(cwd=str(root), autonomy="unleashed", reasoning_effort="high"),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                overnight_summary_path=root / "overnight.md",
                sessions_dir=root / "sess",
                settings_path=root / "settings.json",
                events_path=root / "events.jsonl",
                heartbeat_path=root / "hb.json",
                chat_fn=_chat,
                tool_fn=lambda _r, _s: ToolExecution(output="step-ok", failed=False),
                out=out,
            )
            sess.executor.server_manager = None
            try:
                # 1. Bare /do on empty plan hints /do, /go, and /plan
                self.assertTrue(sess.handle_line("/do"))
                self.assertIn("/do <goal>", out.getvalue())

                # 2. /do with --worktree, @app.py expansion, and reasoning_effort propagation
                out.truncate(0)
                out.seek(0)
                with mock.patch.object(sess, "enable_worktree") as m_wt:
                    self.assertTrue(sess.handle_line("/do --worktree Fix @app.py#L1-L1"))
                m_wt.assert_called_once()
                self.assertTrue(seen_planner_prompts and "VALUE = 42" in seen_planner_prompts[0])
                # Executor steps must preserve decision.reasoning_effort ('high' here)
                exec_decisions = [d for d in seen_decisions if d.reason != ""]
                self.assertTrue(any(d.reasoning_effort == "high" for d in exec_decisions))

                # 3. Bare /go on already-done plan gives actionable hint
                out.truncate(0)
                out.seek(0)
                done_p = default_plan("Already done", ["Done step"])
                done_p["status"] = "done"
                done_p["steps"][0]["status"] = "done"
                save_plan(done_p, sess.plan_path)
                self.assertTrue(sess.handle_line("/go"))
                self.assertIn("plan already done", out.getvalue())

                # 4. /go --swarm routes seamlessly through handle_swarm_cmd
                with mock.patch("engine.cli_commands.handle_swarm_cmd") as m_sw:
                    self.assertTrue(sess.handle_line("/go --swarm Build parallel workers"))
                m_sw.assert_called_once_with(sess, "")

                # 5. --seq overrides --swarm / disables auto-wave, and --swarm --for hands off to polish/deadline
                g_seq, o_seq, e_seq = parse_do_options("--seq Fix sequentially")
                self.assertIsNone(e_seq)
                self.assertTrue(o_seq["seq"])
                self.assertFalse(o_seq["swarm"])
                self.assertEqual(g_seq, "Fix sequentially")

                with (
                    mock.patch("engine.cli_commands.handle_swarm_cmd") as m_sw2,
                    mock.patch.object(sess, "run_plan_execution") as m_rpe,
                ):
                    self.assertTrue(sess.handle_line("/do --swarm --for 10m Build & polish"))
                m_sw2.assert_called_once_with(sess, "")
                m_rpe.assert_called_once()
                self.assertIsNotNone(m_rpe.call_args.kwargs.get("deadline_ts"))
            finally:
                sess.shutdown()

    def test_do_hybrid_auto_wave_and_rescue_telemetry(self):
        from cli import ReplSession
        from core.state import AgentState, default_plan, save_plan
        from engine.executor import StepExecutor, StepResult, ToolExecution
        from engine.swarm import SwarmSummary

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("A = 1\n", encoding="utf-8")
            (root / "b.py").write_text("B = 2\n", encoding="utf-8")
            out = io.StringIO()

            def _multi_wave_chat(msgs, _dec):
                sys_txt = str(msgs[0].get("content") or "")
                if "PLANNER" in sys_txt:
                    return ("1. Edit a.py cleanly.\n2. Edit b.py cleanly.", "stop")
                return ("Step done.", "stop")

            sess = ReplSession(
                state=AgentState(cwd=str(root), autonomy="unleashed"),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                overnight_summary_path=root / "overnight.md",
                sessions_dir=root / "sess",
                settings_path=root / "settings.json",
                events_path=root / "events.jsonl",
                heartbeat_path=root / "hb.json",
                chat_fn=_multi_wave_chat,
                tool_fn=lambda _r, _s: ToolExecution(output="ok", failed=False),
                out=out,
            )
            sess.executor.server_manager = None
            try:
                # Hybrid mode + multi-step disjoint wave -> auto-dispatches run_swarm_waves on plain /do
                sess.online_mode = "hybrid"
                sess.hybrid_swarm = True

                def _fake_waves(_state, plan, **_kwargs):
                    for st in plan.get("steps") or []:
                        st["status"] = "done"
                    plan["status"] = "done"
                    return SwarmSummary(
                        mode="waves",
                        completed_steps=len(plan.get("steps") or []),
                        total_steps=len(plan.get("steps") or []),
                        waves_executed=1,
                        candidates_run=2,
                        mean_agent_tps=45.0,
                    )

                with (
                    mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-test"}, clear=False),
                    mock.patch("engine.swarm.run_swarm_waves", side_effect=_fake_waves) as m_waves,
                    mock.patch.object(sess, "run_plan_execution") as m_seq,
                ):
                    self.assertTrue(sess.handle_line("/do Build a.py and b.py in parallel"))
                m_waves.assert_called_once()
                m_seq.assert_not_called()
                self.assertIn("[swarm auto]", out.getvalue())

                # Passing --seq skips auto-wave and enters sequential run_plan_execution
                out.truncate(0)
                out.seek(0)
                with (
                    mock.patch.dict("os.environ", {"GIN_REMOTE_API_KEY": "sk-test"}, clear=False),
                    mock.patch("engine.swarm.run_swarm_waves", side_effect=_fake_waves) as m_waves_seq,
                    mock.patch.object(sess, "run_plan_execution") as m_seq_only,
                ):
                    self.assertTrue(sess.handle_line("/do --seq Build a.py and b.py sequentially"))
                m_waves_seq.assert_not_called()
                m_seq_only.assert_called_once()

                # Offline mode skips auto-wave on plain /go
                sess.online_mode = "offline"
                out.truncate(0)
                out.seek(0)
                with (
                    mock.patch("engine.swarm.run_swarm_waves", side_effect=_fake_waves) as m_waves_off,
                    mock.patch.object(sess, "run_plan_execution") as m_seq_off,
                ):
                    self.assertTrue(sess.handle_line("/go Build a.py and b.py offline"))
                m_waves_off.assert_not_called()
                m_seq_off.assert_called_once()
            finally:
                sess.shutdown()

        # StepExecutor._try_swarm_rescue passes swarm_status_fn and swarm_log_fn to race_best_of_n_step
        with tempfile.TemporaryDirectory() as tmp2:
            r2 = Path(tmp2)
            p_file = r2 / "plan.json"
            s_file = r2 / "state.md"
            p = default_plan("Rescue test", ["Fix failing module"])
            save_plan(p, p_file)
            status_events: list[tuple[int, int, float]] = []
            logs: list[str] = []

            exe = StepExecutor(
                chat_fn=lambda _m, _d: ("still stuck", "stop"),
                tool_fn=lambda _r, _s: ToolExecution(output="err", failed=True),
                plan_path=p_file,
                state_path=s_file,
                enable_auto_swarm_rescue=True,
                swarm_status_fn=lambda a, t, m: status_events.append((a, t, m)),
                swarm_log_fn=logs.append,
            )

            def _fake_race(state, plan, step, **kwargs):
                kwargs["on_status"](1, 3, 50.0)
                kwargs["on_log"]("  [swarm] rescue log check")
                step["status"] = "done"
                plan["status"] = "done"
                return StepResult(step_id=1, status="done", attempts=1, subturns_used=1, summary="rescued"), SwarmSummary(
                    mode="race", completed_steps=1, total_steps=1, candidates_run=3, winning_worker=1
                )

            with (
                mock.patch.object(exe, "run_step", return_value=StepResult(step_id=1, status="blocked", attempts=1, subturns_used=1, last_error="stuck")),
                mock.patch("engine.swarm.can_isolate_swarm", return_value=True),
                mock.patch("engine.swarm.race_best_of_n_step", side_effect=_fake_race) as m_race,
            ):
                rr = exe.run_until_done(AgentState(cwd=str(r2)), p, summary_path=None)
            self.assertEqual(rr.plan_status, "done")
            m_race.assert_called_once()
            self.assertEqual(status_events, [(1, 3, 50.0)])
            self.assertEqual(logs, ["  [swarm] rescue log check"])


if __name__ == "__main__":
    unittest.main()
