"""Realistic multi-turn agentic evaluation suite + thread-safe native fs_ops tests.

Run automated unit evals:
    python3 -m unittest tests.test_v2_eval -v

Optional live check against a running local llama-server:
    python3 tests/test_v2_eval.py --live
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cli
from core.state import AgentState, default_plan, load_plan, save_plan
from engine import adapters, fs_ops
from engine.adapters import make_chat_fn, make_tool_fn
from engine.executor import StepExecutor
from engine.server import LlamaServerManager


class TestNativeThreadSafeFsOps(unittest.TestCase):
    def test_concurrent_fs_ops_across_cwds_preserve_process_cwd(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            errors: list[Exception] = []

            def _worker(root: str, tag: str) -> None:
                try:
                    for i in range(15):
                        fname = f"mod_{i % 3}.py"
                        w = fs_ops.native_write(fname, f"def fn():\n    return '{tag}_{i}'\n", cwd=root)
                        self.assertIn("wrote ", w)
                        r = fs_ops.native_read(f"{fname} 1 2", cwd=root)
                        self.assertIn(f"1: def fn():", r)
                        g = fs_ops.native_grep(tag, cwd=root)
                        self.assertIn(fname, g)
                        ls_out = fs_ops.native_ls(".", cwd=root)
                        self.assertIn(fname, ls_out)
                except Exception as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=_worker, args=(tmp1, "alpha"))
            t2 = threading.Thread(target=_worker, args=(tmp2, "beta"))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(errors, [])
            self.assertEqual(os.getcwd(), orig_cwd)

    def test_native_edit_indent_rescue_ambiguity_and_line_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "calc.py"
            src.write_text(
                "class Calc:\n"
                "    def add(self, a, b):\n"
                "        res = a + b\n"
                "        return res\n",
                encoding="utf-8",
            )

            # Uniform 4-space indent mismatch in [find] rescues cleanly and shifts [replace]!
            out = fs_ops.native_edit(
                "calc.py",
                "    res = a + b\n    return res",
                "    res = int(a) + int(b)\n    return res",
                cwd=str(root),
            )
            self.assertIn("[indent-normalized]", out)
            updated = src.read_text(encoding="utf-8")
            self.assertIn("        res = int(a) + int(b)\n        return res\n", updated)

            # Real miss produces line-numbered closest lines hint
            miss = fs_ops.native_edit(
                "calc.py",
                "        res = a * b\n        return wrong_var",
                "        return 0",
                cwd=str(root),
            )
            self.assertIn("[find] not found", miss)
            self.assertIn("closest lines near calc.py:", miss)
            self.assertIn("3:         res = int(a) + int(b)", miss)


class TestRealisticMultiTurnEval(unittest.TestCase):
    def test_end_to_end_bugfix_workflow_with_edit_recovery_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mod_path = tmp_dir / "buggy.py"
            test_path = tmp_dir / "test_buggy.py"
            mod_path.write_text(
                "def multiply(a: int, b: int) -> int:\n"
                "    return a + b  # bug\n",
                encoding="utf-8",
            )
            test_path.write_text(
                "import unittest\n"
                "from buggy import multiply\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_mul(self):\n"
                "        self.assertEqual(multiply(3, 4), 12)\n",
                encoding="utf-8",
            )

            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            plan = default_plan(
                "Fix multiply in buggy.py and verify unittest",
                [
                    "Run python3 -m unittest test_buggy.py to inspect failure",
                    "Edit buggy.py multiply() to return a * b",
                    "Re-run python3 -m unittest test_buggy.py to confirm OK",
                ],
            )
            save_plan(plan, plan_path)

            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            tool_fn = make_tool_fn(allow_path=tmp_dir / "allow.txt", log_fn=lambda _m: None)

            call_idx = 0

            def eval_model(msgs, _decision):
                nonlocal call_idx
                call_idx += 1
                user_blob = "\n".join(str(m.get("content") or "") for m in msgs[-2:])

                if "Current Step: #1" in msgs[1]["content"]:
                    if "FAILED" in user_blob or "AssertionError" in user_blob:
                        return "Confirmed AssertionError in test_buggy.py: multiply(3, 4) != 12.", "stop"
                    return "[tool] run python3 -m unittest test_buggy.py", "stop"

                if "Current Step: #2" in msgs[1]["content"]:
                    if "edited " in user_blob:
                        return "Updated multiply() in buggy.py.", "stop"
                    if "[find] not found" in user_blob:
                        # Model uses closest-line hint returned by native_edit to repair!
                        return (
                            "[edit] buggy.py\n"
                            "[find]\n"
                            "    return a + b  # bug\n"
                            "[replace]\n"
                            "    return a * b\n"
                            "END"
                        ), "stop"
                    # Simulate typical small-model typo missing the `# bug` comment first:
                    return (
                        "[edit] buggy.py\n"
                        "[find]\n"
                        "    return a + b\n"
                        "[replace]\n"
                        "    return a * b\n"
                        "END"
                    ), "stop"

                if "Current Step: #3" in msgs[1]["content"]:
                    if "Ran 1 test" in user_blob and "\nOK" in user_blob or user_blob.rstrip().endswith("OK"):
                        return "All 1 test passes cleanly (OK).", "stop"
                    return "[tool] run python3 -m unittest test_buggy.py", "stop"

                return "Done.", "stop"

            ex = StepExecutor(
                chat_fn=eval_model,
                tool_fn=tool_fn,
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=6,
            )
            run_res = ex.run_until_done(st, plan, backoff_seconds=0.0, summary_path=tmp_dir / "summary.md")
            self.assertEqual(run_res.plan_status, "done")
            self.assertEqual(run_res.completed_steps, 3)
            self.assertIn("return a * b", mod_path.read_text(encoding="utf-8"))
            self.assertIn("buggy.py", state_path.read_text(encoding="utf-8"))
            # Whole 3-step run including failure, edit typo rescue, py_compile verify, and retest finishes in <= 8 model calls
            self.assertLessEqual(call_idx, 8)

    def test_planner_prompt_receives_workspace_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine").mkdir()
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")

            seen_prompts: list[str] = []

            def planner_chat(msgs, _dec):
                seen_prompts.append(msgs[-1]["content"])
                return "1. Read app.py\n2. Update x = 2 in app.py\n3. Run python3 -m py_compile app.py", "stop"

            mgr = LlamaServerManager()
            session = cli.ReplSession(
                state=AgentState(cwd=str(root)),
                server_manager=mgr,
                chat_fn=planner_chat,
                tool_fn=lambda r, s: None,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                allow_path=root / "allow.txt",
            )
            try:
                plan = session.create_plan("Update app.py")
                self.assertEqual(len(plan["steps"]), 3)
                self.assertIn("engine/", seen_prompts[0])
                self.assertIn("app.py", seen_prompts[0])
                saved = load_plan(root / "plan.json")
                self.assertEqual(saved["goal"], "Update app.py")
            finally:
                session.worker.stop()

    def test_workspace_symbol_map_injected_in_state_card(self):
        from engine.cli_helpers import parse_plan_response
        from engine.context import build_state_card, build_workspace_symbol_map

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "taskflow"
            pkg.mkdir()
            (pkg / "db.py").write_text(
                "STATUSES = ('todo', 'done')\n"
                "class Task:\n"
                "    title: str\n"
                "    status: str = 'todo'\n"
                "    def to_dict(self): return {}\n"
                "    def mark_done(self, task_id: int) -> bool: return True\n"
                "def add_task(conn, title):\n    return 1\n",
                encoding="utf-8",
            )
            sym_map = build_workspace_symbol_map(str(root))
            self.assertIn("taskflow/db.py:", sym_map)
            self.assertIn("STATUSES", sym_map)
            self.assertIn("class Task@L2-6(title, status | methods: to_dict@5, mark_done(task_id)->bool@6)", sym_map)
            self.assertIn("add_task(conn, title)", sym_map)

            steps, contract = parse_plan_response(
                "CONTRACT: Task(title,status); mark_done(task_id)->bool\n1. Create models.py\n2. Create db.py\n"
            )
            self.assertEqual(len(steps), 2)
            self.assertEqual(contract, "Task(title,status); mark_done(task_id)->bool")

            plan = default_plan("Build stats", ["Create stats.py"])
            plan["contract"] = contract
            card = build_state_card(plan, plan["steps"][0], state_md="", cwd=str(root))
            self.assertIn("API Contract: Task(title,status); mark_done(task_id)->bool", card)
            self.assertIn("Module Symbols:", card)
            self.assertIn("add_task(conn, title)", card)

            # Default ~/.gintools/data/state.md must NOT mask external /tmp/ project Module Symbols
            ext_card = build_state_card(plan, plan["steps"][0], state_md=None, cwd=str(root))
            self.assertIn("Module Symbols:", ext_card)
            self.assertIn("taskflow/db.py:", ext_card)
            self.assertNotIn("File & Symbol Map:", ext_card)


class TestNativeStructuredToolCalling(unittest.TestCase):
    def test_stream_delta_tool_calls_assembly_and_execution(self):
        import io
        import json
        from unittest import mock
        from engine.chat_client import EXECUTOR_TOOL_SCHEMAS, make_chat_fn, stream_llama_chat
        from engine.router import RouteDecision

        sse = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"ed","arguments":"{\\"path\\":"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"it","arguments":"\\"mod.py\\",\\"find\\":\\"X = 1\\",\\"replace\\":\\"X = 2\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
            b"data: [DONE]\n",
        ]

        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def __iter__(self):
                return iter(sse)

        seen_payloads: list[dict] = []

        def _fake_urlopen(req, timeout=45.0):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _Resp()

        with mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            reply, reason = stream_llama_chat(
                "http://127.0.0.1:8080",
                "qwen4",
                [{"role": "user", "content": "update mod.py"}],
                tools=EXECUTOR_TOOL_SCHEMAS,
                tool_choice="auto",
                show_thoughts=False,
                suppress_stream=True,
                stream_out=io.StringIO(),
            )

        self.assertEqual(reason, "tool_calls")
        self.assertEqual(reply, "[edit] mod.py\n[find]\nX = 1\n[replace]\nX = 2\nEND")
        self.assertIn("tools", seen_payloads[0])
        self.assertEqual(seen_payloads[0]["tool_choice"], "auto")

        # HTTP 400 on tools unsupported falls back automatically without tools= and caches fallback
        import urllib.error
        call_payloads: list[dict] = []

        def _fake_fallback(req, timeout=45.0):
            payload = json.loads(req.data.decode("utf-8"))
            call_payloads.append(payload)
            if "tools" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":{"message":"tools require --jinja"}}'),
                )
            return _Resp()

        st = AgentState(cwd="/tmp", active_server_model="xs", active_toolbox="all")
        mgr = LlamaServerManager()
        mgr.check_health = lambda *a, **kw: True  # type: ignore[method-assign]
        mgr.ensure_tier = lambda _s, t: t  # type: ignore[method-assign]
        seen_modes_ok: list[str] = []
        chat_ok = make_chat_fn(
            AgentState(cwd="/tmp", active_server_model="xs"),
            mgr,
            show_thoughts=False,
            use_heartbeat=False,
            suppress_stream=True,
            on_tool_mode=seen_modes_ok.append,
            stream_out=io.StringIO(),
        )
        dec = RouteDecision("xs", "xs", False, "active", use_tools=True)
        with mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            chat_ok([{"role": "user", "content": "native check"}], dec)
        self.assertEqual(seen_modes_ok, ["native_tool_calls"])

        seen_modes_fb: list[str] = []
        chat_fn = make_chat_fn(
            st,
            mgr,
            show_thoughts=False,
            use_heartbeat=False,
            suppress_stream=True,
            on_tool_mode=seen_modes_fb.append,
            stream_out=io.StringIO(),
        )
        with mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_fallback):
            r1, _ = chat_fn([{"role": "user", "content": "go"}], dec)
            r2, _ = chat_fn([{"role": "user", "content": "go again"}], dec)
        self.assertIn("[edit] mod.py", r1)
        self.assertIn("[edit] mod.py", r2)
        self.assertEqual(seen_modes_fb, ["fallback_400"])
        self.assertEqual(len(call_payloads), 3)
        self.assertIn("tools", call_payloads[0])
        self.assertNotIn("tools", call_payloads[1])
        self.assertNotIn("tools", call_payloads[2])

    def test_executor_passes_use_tools_until_wrap_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st = AgentState(cwd=str(root), autonomy="autonomous")
            plan = default_plan("Write f.py", ["Write f.py"])
            seen_use_tools: list[bool] = []

            def _chat(msgs, dec):
                seen_use_tools.append(bool(getattr(dec, "use_tools", False)))
                if len(seen_use_tools) == 1:
                    return "[write] f.py\nOK = 1\nEND", "stop"
                return "Done writing f.py.", "stop"

            ex = StepExecutor(
                chat_fn=_chat,
                tool_fn=make_tool_fn(allow_path=root / "allow.txt", confirm_fn=lambda _p: "y", log_fn=lambda _m: None),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                max_subturns=2,
            )
            res = ex.run_step(st, plan, plan["steps"][0], is_final_step=True)
            self.assertEqual(res.status, "done")
            self.assertEqual(seen_use_tools, [True, False])

    def test_chat_tool_profile_and_web_note_tool_calls(self):
        import io
        import json
        from unittest import mock
        from engine.chat_client import CHAT_TOOL_SCHEMAS, EXECUTOR_TOOL_SCHEMAS, make_chat_fn
        from engine.repl_turns import run_chat_turn_loop
        from engine.router import ModelRouter, RouteDecision

        self.assertGreater(len(CHAT_TOOL_SCHEMAS), len(EXECUTOR_TOOL_SCHEMAS))
        chat_names = {t["function"]["name"] for t in CHAT_TOOL_SCHEMAS}
        for required_name in ("web", "fetch", "note", "remember", "recall", "forget", "inv", "see", "speak", "match", "img"):
            self.assertIn(required_name, chat_names)

        sse = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"web","arguments":"{\\"query\\":\\"mdn Array.map\\"}"}},{"index":1,"id":"c2","function":{"name":"note","arguments":"{\\"arg\\":\\"add Title | body\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
            b"data: [DONE]\n",
        ]

        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def __iter__(self):
                return iter(sse)

        seen_payloads: list[dict] = []

        def _fake_urlopen(req, timeout=45.0):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _Resp()

        st = AgentState(cwd="/tmp", active_server_model="xs", active_toolbox="all")
        mgr = LlamaServerManager()
        mgr.check_health = lambda *a, **kw: True  # type: ignore[method-assign]
        mgr.ensure_tier = lambda _s, t: t  # type: ignore[method-assign]
        chat_fn = make_chat_fn(st, mgr, show_thoughts=False, use_heartbeat=False, suppress_stream=True, stream_out=io.StringIO())
        dec = RouteDecision("xs", "xs", False, "normal", use_tools=True, tool_profile="chat")
        with mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            reply, _ = chat_fn([{"role": "user", "content": "search"}], dec)
        self.assertIn("[tool] web mdn Array.map", reply)
        self.assertIn("[tool] note add Title | body", reply)
        sent_names = {t["function"]["name"] for t in seen_payloads[0]["tools"]}
        self.assertEqual(sent_names, chat_names)

        # run_chat_turn_loop passes use_tools=True, tool_profile="chat" to chat_fn.
        seen_decisions: list[RouteDecision] = []

        class _FakeWorker:
            cancel_event = __import__("threading").Event()

        class _FakeSession:
            state = AgentState(cwd="/tmp")
            router = ModelRouter()
            route_mode = "auto"
            max_chat_subturns = 2
            verbose = False
            async_term = None
            worker = _FakeWorker()
            def _println(self, _m):
                pass
            def chat_fn(self, _msgs, d):
                seen_decisions.append(d)
                return "All done.", "stop"
            def tool_fn(self, _reply, _st):
                return None

        run_chat_turn_loop(_FakeSession(), "remember test | k | v")
        self.assertEqual(len(seen_decisions), 1)
        self.assertTrue(seen_decisions[0].use_tools)
        self.assertEqual(seen_decisions[0].tool_profile, "chat")

        # StepExecutor chooses "executor" profile for coding steps and "chat" profile when step uses web/note/memory.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles: list[str] = []

            def _exec_chat(_msgs, d):
                profiles.append(getattr(d, "tool_profile", ""))
                return "Checked step.", "stop"

            ex = StepExecutor(
                chat_fn=_exec_chat,
                tool_fn=make_tool_fn(allow_path=root / "allow.txt", confirm_fn=lambda _p: "y", log_fn=lambda _m: None),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                max_subturns=1,
            )
            p_code = default_plan("Inspect repo", ["Check workspace status"])
            ex.run_step(AgentState(cwd=str(root), autonomy="autonomous"), p_code, p_code["steps"][0], is_final_step=True)
            p_web = default_plan("Search docs", ["Search web for MDN docs and save note"])
            ex.run_step(AgentState(cwd=str(root), autonomy="autonomous"), p_web, p_web["steps"][0], is_final_step=True)
            self.assertEqual(profiles, ["executor", "chat"])


def _run_live_eval() -> int:
    """Optional live smoke benchmark against an already-running local llama-server."""
    import json
    import urllib.request
    adapters.load_dotenv()
    mgr = LlamaServerManager()
    if not mgr.check_health(timeout=1.5):
        print(f"SKIP live eval: llama-server not reachable at {mgr.base_url}")
        return 0
    live_model = ""
    try:
        req = urllib.request.Request(mgr.base_url.rstrip("/") + "/v1/models", headers={"User-Agent": "gintools/2.0"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict):
            live_model = str(models[0].get("id") or "").strip()
    except Exception:
        live_model = ""

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "sample.py"
        target.write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
        st = AgentState(cwd=str(root), autonomy="autonomous", active_server_model=live_model)
        from engine.chat_client import stream_llama_chat

        def chat_fn(msgs, decision):  # type: ignore[misc]
            max_tok = 1024 if getattr(decision, "wrap_up", False) else 1536
            return stream_llama_chat(
                mgr.base_url,
                live_model or decision.model,
                msgs,
                max_tokens=max_tok,
                show_thoughts=False,
                suppress_stream=True,
            )

        tool_fn = make_tool_fn(allow_path=root / "allow.txt", confirm_fn=lambda _p: "y", log_fn=lambda _m: None)
        plan = default_plan("Change greet() in sample.py to return 'hello ' + name", [
            "Read sample.py and edit greet() so it returns 'hello ' + name",
            "Run python3 -c \"import sample; assert sample.greet('gin')=='hello gin'\" in " + str(root),
        ])
        save_plan(plan, root / "plan.json")
        ex = StepExecutor(
            chat_fn=chat_fn,
            tool_fn=tool_fn,
            server_manager=None,
            plan_path=root / "plan.json",
            state_path=root / "state.md",
        )
        res = ex.run_until_done(st, plan, backoff_seconds=0.0)
        print(f"Live eval status={res.plan_status} completed={res.completed_steps}/{res.total_steps}")
        if res.plan_status != "done":
            if res.halted_reason:
                print(f"  halted_reason={res.halted_reason}")
            for sr in res.step_results:
                print(f"  step {sr.step_id}: status={sr.status} err={sr.last_error}")
        return 0 if res.plan_status == "done" else 1


if __name__ == "__main__":
    if "--live" in sys.argv:
        raise SystemExit(_run_live_eval())
    unittest.main()
