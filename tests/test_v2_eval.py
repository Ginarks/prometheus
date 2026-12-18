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
