"""Tests for Philosopher's Stone upgrades: Toolboxes, Prior-Art, Live Filtering, Escalation, Compaction, and MCP."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from cli import ReplSession
from core.state import AgentState
from engine import chat_client, mcp_client, prior_art, repl_turns, swarm, tool_norm, tool_registry, toolboxes
from engine.chat_client import ContextOverflowError
from engine.router import RouteDecision


class PhilosopherStoneUpgradesTests(unittest.TestCase):
    def test_toolboxes_infer_filter_compose_and_save_tokens(self):
        all_n, all_tok = toolboxes.estimate_toolbox_tokens("all")
        code_n, code_tok = toolboxes.estimate_toolbox_tokens("coding")
        art_n, art_tok = toolboxes.estimate_toolbox_tokens("creative_3d")

        # Significant real token savings on local 32k context
        self.assertLess(code_n, all_n)
        self.assertLess(code_tok, all_tok * 0.60)
        self.assertLess(art_tok, all_tok)

        # Auto-inference picks the right lean kit
        self.assertIn("creative_3d", toolboxes.infer_toolboxes("fix the 3D hand rig and bake PBR textures"))
        self.assertIn("coding", toolboxes.infer_toolboxes("refactor parser.py and run unittest"))
        self.assertIn("vision", toolboxes.infer_toolboxes("ocr error screenshot and compare renders"))

        # Multi-toolbox composition keeps MCP tools intact
        sample_schemas = list(tool_registry.build_openai_tool_schemas(include_extras=True)) + [
            {"type": "function", "function": {"name": "mcp_demo_ping", "description": "ping", "parameters": {"type": "object"}}}
        ]
        filt = toolboxes.filter_schemas_for_toolbox(sample_schemas, "coding,vision")
        names = {s["function"]["name"] for s in filt}
        self.assertIn("edit", names)
        self.assertIn("see", names)
        self.assertIn("mcp_demo_ping", names)
        self.assertNotIn("gen_3d", names)

        # `/toolbox` REPL command works cleanly
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                allow_path=Path(tmp) / "allow.txt",
                events_path=Path(tmp) / "events.jsonl",
                heartbeat_path=Path(tmp) / "hb.json",
                heartbeat_md_path=Path(tmp) / "hb.md",
                control_path=Path(tmp) / "ctrl.json",
                settings_path=Path(tmp) / "settings.json",
                sessions_dir=Path(tmp) / "sessions",
                out=buf,
                headless=True,
            )
            sess.handle_line("/toolbox coding")
            self.assertEqual(sess.state.active_toolbox, "coding")
            self.assertIn("saves ~", buf.getvalue())
            buf.truncate(0)
            buf.seek(0)
            sess.handle_line("/toolbox")
            self.assertIn("* coding", buf.getvalue())

    def test_adaptive_compaction_overflow_retry_and_hysteresis(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                allow_path=Path(tmp) / "allow.txt",
                events_path=Path(tmp) / "events.jsonl",
                heartbeat_path=Path(tmp) / "hb.json",
                heartbeat_md_path=Path(tmp) / "hb.md",
                control_path=Path(tmp) / "ctrl.json",
                settings_path=Path(tmp) / "settings.json",
                sessions_dir=Path(tmp) / "sessions",
                out=buf,
                headless=True,
            )
            sess.state.msgs = [{"role": "system", "content": "sys"}] + [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + ("x" * 200)}
                for i in range(14)
            ]
            compact_calls: list[dict] = []

            def _fake_compact(*, use_llm=True, keep_recent_msgs=8):
                compact_calls.append({"use_llm": use_llm, "keep": keep_recent_msgs})
                if len(sess.state.msgs) > 5:
                    dropped = len(sess.state.msgs) - 5
                    sess.state.msgs = [sess.state.msgs[0], *sess.state.msgs[-4:]]
                    return dropped
                return 0

            llm_calls = 0

            def _fake_chat(msgs, decision):
                nonlocal llm_calls
                llm_calls += 1
                if llm_calls == 1:
                    raise ContextOverflowError("HTTP 400 context length exceeded", status_code=400)
                return "Recovered cleanly after compacting!", "stop"

            sess.compact_history = _fake_compact  # type: ignore[assignment]
            sess.chat_fn = _fake_chat
            repl_turns.run_chat_turn_loop(sess, "hello after long chat")

            # Compacted once on overflow and retried cleanly without failing the turn
            self.assertEqual(llm_calls, 2)
            self.assertEqual(len(compact_calls), 1)
            self.assertFalse(sess._compact_armed)
            self.assertIn("overflow recovery compacted", buf.getvalue())
            self.assertEqual(sess.state.msgs[-1]["content"], "Recovered cleanly after compacting!")

    def test_mcp_stdio_drains_invalid_utf8_stderr_and_enforces_deadline(self):
        script = textwrap.dedent(
            r"""
            import json, sys, time
            # Emit invalid UTF-8 bytes onto stderr right at startup to verify safe draining.
            sys.stderr.buffer.write(b"\xff\xfeBAD_UTF8_LOG hello from stderr\n")
            sys.stderr.buffer.flush()
            for raw in sys.stdin:
                req = json.loads(raw)
                rid = req.get("id")
                method = req.get("method")
                if method == "initialize":
                    resp = {"jsonrpc": "2.0", "id": rid, "result": {"capabilities": {}}}
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
                elif method == "tools/list":
                    resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "hang", "description": "hangs"}]}}
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
                elif method == "tools/call":
                    time.sleep(5.0)
            """
        )
        client = mcp_client.StdioMcpClient("test_srv", sys.executable, ["-u", "-c", script], timeout=0.6)
        try:
            tools = client.list_tools()
            self.assertEqual(len(tools), 1)
            self.assertEqual(tools[0]["name"], "hang")
            # Invalid UTF-8 stderr was drained safely without crashing or losing the text
            self.assertIn("BAD_UTF8_LOG", client.recent_stderr(5))
            # Per-call deadline terminates wait cleanly instead of freezing forever
            with self.assertRaises(mcp_client.McpError) as ctx:
                client.call_tool("hang", {})
            self.assertIn("timed out", str(ctx.exception))
        finally:
            client.close()
            self.assertIsNone(client._proc)

    def test_prior_art_offline_corpus_and_online_vpn_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            commits_p = tmp_p / "commits.jsonl"
            votes_p = tmp_p / "votes.json"
            cache_p = tmp_p / "cache.json"
            rows = [
                {
                    "repo": "demo/harness",
                    "sha": "abc12345",
                    "date": "2026-12-10",
                    "author": "alice",
                    "subject": "feat(compact): add hysteresis compaction retry",
                    "body_snippet": "avoid thrashing context window when near limit",
                    "buckets": ["memory_compaction", "context_kv_cache"],
                    "url": "https://github.com/demo/harness/commit/abc12345",
                },
                {
                    "repo": "demo/mcp",
                    "sha": "def67890",
                    "date": "2026-12-11",
                    "author": "bob",
                    "subject": "fix(mcp): drain stderr safely on invalid utf-8",
                    "body_snippet": "prevents deadlock on stdio transport",
                    "buckets": ["mcp_plugins"],
                    "url": "https://github.com/demo/mcp/commit/def67890",
                },
            ]
            commits_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            votes_p.write_text(
                json.dumps({"def67890": {"vote": 2, "note": "critical deadlock fix"}}),
                encoding="utf-8",
            )

            # Offline default makes 0 network calls and filters by bucket + reflects votes/notes
            with mock.patch("engine.prior_art.open_remote_request") as m_http:
                out_off = prior_art.native_prior_art(
                    "deadlock | bucket:mcp_plugins",
                    online_mode="offline",
                    commits_path=commits_p,
                    votes_path=votes_p,
                    cache_path=cache_p,
                )
                m_http.assert_not_called()
            self.assertIn("offline $0", out_off)
            self.assertIn("demo/mcp", out_off)
            self.assertIn("critical deadlock fix", out_off)
            self.assertNotIn("demo/harness", out_off)

            # Online mode is strictly blocked when online_mode='offline'
            with mock.patch("engine.prior_art.open_remote_request") as m_http:
                out_blocked = prior_art.native_prior_art(
                    "python compaction | so",
                    online_mode="offline",
                    commits_path=commits_p,
                    votes_path=votes_p,
                    cache_path=cache_p,
                )
                m_http.assert_not_called()
            self.assertIn("blocked: online_mode=offline", out_blocked)

            # Opt-in online Stack Overflow lookup uses open_remote_request + caches repeat query
            fake_payload = json.dumps(
                {
                    "items": [
                        {
                            "score": 42,
                            "answer_count": 3,
                            "is_answered": True,
                            "title": "How to handle context compaction hysteresis",
                            "link": "https://stackoverflow.com/q/123",
                        }
                    ]
                }
            ).encode("utf-8")

            class _FakeResp:
                headers = {"Content-Encoding": ""}

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, _n=-1):
                    return fake_payload

            with mock.patch("engine.prior_art.open_remote_request", return_value=_FakeResp()) as m_http:
                out_so_1 = prior_art.native_prior_art(
                    "compaction hysteresis | so",
                    online_mode="hybrid",
                    require_vpn="mullvad",
                    commits_path=commits_p,
                    votes_path=votes_p,
                    cache_path=cache_p,
                )
                out_so_2 = prior_art.native_prior_art(
                    "compaction hysteresis | so",
                    online_mode="hybrid",
                    require_vpn="mullvad",
                    commits_path=commits_p,
                    votes_path=votes_p,
                    cache_path=cache_p,
                )
                self.assertEqual(m_http.call_count, 1)
            self.assertIn("Stack Overflow", out_so_1)
            self.assertIn("stackoverflow.com/q/123", out_so_1)
            self.assertIn("(cached)", out_so_2)

            # Missing corpus degrades gracefully
            out_miss = prior_art.native_prior_art(
                "anything",
                online_mode="offline",
                commits_path=tmp_p / "missing.jsonl",
                votes_path=votes_p,
                cache_path=cache_p,
            )
            self.assertIn("local corpus not found", out_miss)

    def test_research_toolbox_and_live_chat_client_filtering_plus_swarm_propagation(self):
        # `research` toolbox exists, auto-infers on prior-art queries, and keeps `coding` lean
        self.assertIn("research", toolboxes.TOOLBOX_SPECS)
        self.assertIn("research", toolboxes.infer_toolboxes("check prior art on stackoverflow for MCP patterns"))
        all_n, all_tok = toolboxes.estimate_toolbox_tokens("all")
        code_n, code_tok = toolboxes.estimate_toolbox_tokens("coding")
        res_n, _res_tok = toolboxes.estimate_toolbox_tokens("research")
        self.assertLess(code_n, all_n)
        self.assertLess(code_tok, all_tok * 0.60)
        self.assertLess(res_n, all_n)

        # Structured JSON normalization for prior_art and escalate
        self.assertIn(
            "[tool] prior_art mcp stdio | so | bucket:mcp_plugins | limit:5",
            tool_norm._format_parsed_call(
                "prior_art",
                {"query": "mcp stdio", "mode": "so", "bucket": "mcp_plugins", "limit": 5},
            ),
        )
        self.assertIn(
            "[tool] escalate refactor auth layer",
            tool_norm._format_parsed_call("escalate", {"goal": "refactor auth layer"}),
        )

        # Swarm worker state inherits active_toolbox
        base_st = AgentState(cwd=".", active_toolbox="research")
        cloned = swarm._clone_worker_state(base_st, "/tmp/worker")
        self.assertEqual(cloned.active_toolbox, "research")

        # Live chat_client filters OpenAI tool schemas based on state.active_toolbox
        captured_tools: list[list[str]] = []

        def _fake_stream(url, model_id, msgs, **kwargs):
            ts = kwargs.get("tools") or []
            captured_tools.append([t["function"]["name"] for t in ts])
            return "ok", "stop"

        class _FakeSrv:
            base_url = "http://127.0.0.1:8080"
            live_n_ctx = 16384

            def check_health(self):
                return True

            def ensure_tier(self, _st, _tier):
                return None

        dec = RouteDecision(tier="caveman", model="local", wrap_up=False, reason="test", use_tools=True, tool_profile="chat")
        with mock.patch("engine.chat_client.stream_llama_chat", side_effect=_fake_stream):
            st_code = AgentState(cwd=".", active_toolbox="coding")
            fn_code = chat_client.make_chat_fn(
                st_code,
                _FakeSrv(),
                online_mode="offline",
                include_extra_tools=True,
                use_heartbeat=False,
                suppress_stream=True,
            )
            fn_code([{"role": "user", "content": "fix bug in parser.py"}], dec)
            self.assertTrue(captured_tools)
            names_code = set(captured_tools[-1])
            self.assertIn("edit", names_code)
            self.assertIn("escalate", names_code)
            self.assertNotIn("gen_3d", names_code)
            self.assertNotIn("prior_art", names_code)

            st_res = AgentState(cwd=".", active_toolbox="research")
            fn_res = chat_client.make_chat_fn(
                st_res,
                _FakeSrv(),
                online_mode="offline",
                include_extra_tools=True,
                use_heartbeat=False,
                suppress_stream=True,
            )
            fn_res([{"role": "user", "content": "find prior art"}], dec)
            names_res = set(captured_tools[-1])
            self.assertIn("prior_art", names_res)
            self.assertNotIn("gen_3d", names_res)

            st_auto = AgentState(cwd=".", active_toolbox="auto")
            fn_auto = chat_client.make_chat_fn(
                st_auto,
                _FakeSrv(),
                online_mode="offline",
                include_extra_tools=True,
                use_heartbeat=False,
                suppress_stream=True,
            )
            fn_auto([{"role": "user", "content": "fix 3D hand rig and sculpt mesh"}], dec)
            names_auto = set(captured_tools[-1])
            self.assertIn("gen_3d", names_auto)
            self.assertNotIn("prior_art", names_auto)

    def test_chat_subturn_limit_chips_and_escalate_to_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            sess = ReplSession(
                state=AgentState(cwd=tmp, autonomy="cautious"),
                plan_path=Path(tmp) / "plan.json",
                state_path=Path(tmp) / "state.md",
                allow_path=Path(tmp) / "allow.txt",
                events_path=Path(tmp) / "events.jsonl",
                heartbeat_path=Path(tmp) / "hb.json",
                heartbeat_md_path=Path(tmp) / "hb.md",
                control_path=Path(tmp) / "ctrl.json",
                settings_path=Path(tmp) / "settings.json",
                sessions_dir=Path(tmp) / "sessions",
                out=buf,
                headless=True,
            )
            sess.max_chat_subturns = 1
            sess.tool_fn = lambda _r, _s: "inspected ok"
            call_n = 0

            def _loop_chat(_msgs, decision):
                nonlocal call_n
                call_n += 1
                if decision.wrap_up:
                    return "Partial summary.", "stop"
                return "[tool] ls .", "stop"

            sess.chat_fn = _loop_chat
            repl_turns.run_chat_turn_loop(sess, "audit every module in this repo")
            self.assertGreaterEqual(len(sess.quick_actions), 2)
            self.assertEqual(sess.quick_actions[0].label, "continue in /do")
            self.assertEqual(sess.quick_actions[0].command, "/do audit every module in this repo")
            self.assertIn("/1 continue in /do", buf.getvalue())

            # Model-initiated `[tool] escalate` creates plan & pauses under cautious autonomy
            plan_calls: list[str] = []
            exec_calls: list[bool] = []
            sess.create_plan = lambda g, **_kw: plan_calls.append(g) or {"goal": g, "steps": []}  # type: ignore[assignment]
            sess.run_plan_execution = lambda *, until_done=False, **_kw: exec_calls.append(until_done)  # type: ignore[assignment]
            sess.chat_fn = lambda _msgs, _d: ("[tool] escalate Refactor engine modules cleanly", "stop")
            repl_turns.run_chat_turn_loop(sess, "refactor engine modules")
            self.assertEqual(plan_calls, ["Refactor engine modules cleanly"])
            self.assertEqual(exec_calls, [])
            self.assertIn("autonomy=cautious", buf.getvalue())

            # Under autonomous mode it creates plan AND executes
            sess.state.autonomy = "autonomous"
            repl_turns.run_chat_turn_loop(sess, "refactor engine modules")
            self.assertEqual(len(plan_calls), 2)
            self.assertEqual(exec_calls, [True])

            # Blocked inside swarm soldier / active plan executor
            sess._in_plan_exec = True
            self.assertFalse(repl_turns._try_handle_chat_escalation(sess, "[tool] escalate nested", "nested"))
            sess._in_plan_exec = False
            with mock.patch("engine.swarm._is_inside_swarm_soldier", return_value=True):
                self.assertFalse(repl_turns._try_handle_chat_escalation(sess, "[tool] escalate nested", "nested"))


if __name__ == "__main__":
    unittest.main()
