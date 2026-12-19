"""Tests for v7 Prometheus Swarm, Test-Time Compute Best-of-N, Reflexion Lessons, and Parallel Server Slots."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from cli import ReplSession
from core.state import AgentState, default_plan, load_plan, save_plan
from engine.adapters import make_tool_fn
from engine.chat_client import stream_llama_chat
from engine.executor import StepExecutor
from engine.hardware import apply_parallel_flags, recommend_parallel_slots
from engine.hooks import load_project_instructions, record_project_lesson
from engine.router import ModelRouter, RouteDecision
from engine.server import LlamaServerManager
from engine.swarm import plan_step_waves, race_best_of_n_step, run_swarm_waves


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "-C", str(root), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test User"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@local"], check=True, capture_output=True)
    (root / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "commit", "-m", "init"], check=True, capture_output=True)


class TestParallelSlotsAndReflexion(unittest.TestCase):
    def test_parallel_flags_server_command_and_temperature_forwarding(self) -> None:
        argv = apply_parallel_flags(["llama-server", "-m", "model.gguf", "-np", "1"], 4)
        self.assertIn("--parallel", argv)
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")
        self.assertIn("--cont-batching", argv)
        self.assertGreaterEqual(recommend_parallel_slots(), 1)

        mgr = LlamaServerManager(tier_cmds={"caveman": "llama-server -m /tmp/m.gguf"})
        mgr.set_parallel_slots(3)
        built = mgr.build_tier_command("caveman")
        self.assertEqual(built[built.index("--parallel") + 1], "3")

        captured_payload: list[dict] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n'
                yield b"data: [DONE]\n"

        def _fake_urlopen(req, timeout=45.0):
            captured_payload.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp()

        with patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            txt, _reason = stream_llama_chat(
                "http://127.0.0.1:8080",
                "caveman",
                [{"role": "user", "content": "hi"}],
                temperature=0.65,
                suppress_stream=True,
            )
        self.assertEqual(txt, "ok")
        self.assertAlmostEqual(captured_payload[0]["temperature"], 0.65)

    def test_reflexion_lesson_recording_and_auto_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertTrue(record_project_lesson(root, "Use startGame export cleanly"))
            self.assertFalse(record_project_lesson(root, "Use startGame export cleanly"))
            loaded = load_project_instructions(root, max_chars=800)
            self.assertIn(".prometheus/lessons.md", loaded)
            self.assertIn("Use startGame export cleanly", loaded)

            # Executor records a recovery lesson when auto_record_lessons=True and attempt > 1 succeeds
            tool_fn = make_tool_fn()
            st = AgentState(cwd=str(root))
            plan = default_plan("Write helper", ["Write helper.py cleanly"])
            step = plan["steps"][0]
            step["attempts"] = 1
            step["last_error"] = "NameError: missing helper"

            calls = iter(
                [
                    ("[write] helper.py\ndef add(a, b):\n    return a + b\nEND", "stop"),
                    ("Created helper.py cleanly.", "stop"),
                ]
            )
            ex = StepExecutor(
                chat_fn=lambda _m, _d: next(calls),
                tool_fn=tool_fn,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                auto_record_lessons=True,
            )
            res = ex.run_step(st, plan, step)
            self.assertEqual(res.status, "done")
            lessons_txt = (root / ".prometheus" / "lessons.md").read_text(encoding="utf-8")
            self.assertIn("NameError: missing helper", lessons_txt)


class TestSwarmWavesAndBestOfN(unittest.TestCase):
    def test_plan_step_waves_groups_disjoint_files_and_keeps_barriers(self) -> None:
        steps = [
            {"id": 1, "instruction": "Create alpha.py implementing alpha()", "status": "pending"},
            {"id": 2, "instruction": "Create beta.py implementing beta()", "status": "pending"},
            {"id": 3, "instruction": "Update beta.py helper docstring", "status": "pending"},
            {"id": 4, "instruction": "Integrate alpha.py and beta.py and run all tests", "status": "pending"},
        ]
        waves = plan_step_waves(steps, max_parallel=4)
        self.assertEqual([[s["id"] for s in w] for w in waves], [[1, 2], [3], [4]])

    def test_run_swarm_waves_executes_disjoint_soldiers_and_merges_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            # Pre-existing uncommitted file in origin workspace must survive inside worktrees & origin!
            (root / "shared.py").write_text("BASE = 10\n", encoding="utf-8")

            st = AgentState(cwd=str(root))
            plan = default_plan(
                "Build parallel modules",
                [
                    "Create mod_a.py importing BASE from shared and defining val_a()",
                    "Create mod_b.py importing BASE from shared and defining val_b()",
                    "Create app.py importing mod_a and mod_b and verify everything works cleanly",
                ],
            )
            tool_fn = make_tool_fn()

            def _chat(msgs, _dec):
                card = msgs[1]["content"]
                # Return plain completion once Latest Tool Output shows write succeeded
                if "Latest Tool Output:\nwrote " in card:
                    return "Step written cleanly and ready.", "stop"
                if "mod_a.py" in card and "Create mod_a.py" in card:
                    return "[write] mod_a.py\nfrom shared import BASE\ndef val_a(): return BASE + 1\nEND", "stop"
                if "mod_b.py" in card and "Create mod_b.py" in card:
                    return "[write] mod_b.py\nfrom shared import BASE\ndef val_b(): return BASE + 2\nEND", "stop"
                return "[write] app.py\nfrom mod_a import val_a\nfrom mod_b import val_b\nTOTAL = val_a() + val_b()\nEND", "stop"

            summary = run_swarm_waves(
                st,
                plan,
                chat_fn=_chat,
                tool_fn=tool_fn,
                router=ModelRouter(),
                max_parallel=2,
            )
            self.assertEqual(summary.completed_steps, 3)
            self.assertEqual(summary.waves_executed, 2)
            self.assertTrue((root / "mod_a.py").is_file())
            self.assertTrue((root / "mod_b.py").is_file())
            self.assertTrue((root / "app.py").is_file())

            wt_list = subprocess.run(["git", "-C", str(root), "worktree", "list"], capture_output=True, text=True)
            self.assertEqual(len([ln for ln in wt_list.stdout.splitlines() if ln.strip()]), 1)

    def test_best_of_n_race_picks_verified_winner_and_discards_failing_soldier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            (root / "calc.py").write_text("def mul(a, b):\n    return a + b  # BUG\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "calc.py"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(root), "commit", "-m", "add buggy calc"], check=True, capture_output=True)

            st = AgentState(cwd=str(root))
            plan = default_plan("Fix calc", ["Fix mul(a, b) in calc.py to return a * b"])
            step = plan["steps"][0]
            tool_fn = make_tool_fn()
            lock = threading.Lock()
            seen_temps: list[float] = []

            def _chat(msgs, dec):
                sys_msg = msgs[0]["content"]
                if "Swarm Officer" in sys_msg:
                    return "WINNER: 2", "stop"
                card = msgs[1]["content"]
                with lock:
                    if dec.temperature is not None:
                        seen_temps.append(dec.temperature)
                if "Latest Tool Output:\nwrote " in card or "Latest Tool Output:\nedited " in card:
                    return "Fixed calc.py mul implementation.", "stop"
                # Soldier #1 (temp=0.1) intentionally introduces a bug; Soldier #2/#3 return valid a * b
                if dec.temperature is not None and dec.temperature < 0.2:
                    return "[write] calc.py\ndef mul(a, b):\n    return a - b\nEND", "stop"
                return "[write] calc.py\ndef mul(a, b):\n    return a * b\nEND", "stop"

            def _verify(_s, _paths, w_state):
                txt = (Path(w_state.cwd) / "calc.py").read_text(encoding="utf-8")
                if "a * b" in txt:
                    return True, "mul ok"
                return False, "mul broken"

            res, summary = race_best_of_n_step(
                st,
                plan,
                step,
                chat_fn=_chat,
                tool_fn=tool_fn,
                router=ModelRouter(),
                verify_fn=_verify,
                n_candidates=3,
            )
            self.assertEqual(res.status, "done")
            self.assertEqual(summary.candidates_run, 3)
            self.assertIn(summary.winning_worker, (2, 3))
            self.assertIn("a * b", (root / "calc.py").read_text(encoding="utf-8"))
            self.assertTrue(len(seen_temps) >= 3)

            wt_list = subprocess.run(["git", "-C", str(root), "worktree", "list"], capture_output=True, text=True)
            self.assertEqual(len([ln for ln in wt_list.stdout.splitlines() if ln.strip()]), 1)

    def test_cli_swarm_commands_status_and_waves(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            plan_path = root / "plan.json"
            state_path = root / "state.md"
            save_plan(default_plan("Check swarm cli", ["Create one.py", "Create two.py"]), plan_path)

            out_lines: list[str] = []

            def _chat(msgs, _dec):
                card = msgs[1]["content"]
                if "Latest Tool Output:\nwrote " in card:
                    return "Done.", "stop"
                fname = "one.py" if "one.py" in card else "two.py"
                return f"[write] {fname}\nX = 1\nEND", "stop"

            sess = ReplSession(
                state=AgentState(cwd=str(root)),
                plan_path=plan_path,
                state_path=state_path,
                chat_fn=_chat,
                out=type("_Out", (), {"write": lambda _s, t: out_lines.append(t), "flush": lambda _s: None})(),
            )
            self.assertTrue(sess.handle_line("/swarm status"))
            self.assertTrue(sess.handle_line("/swarm waves 2"))
            joined = "".join(out_lines)
            self.assertIn("[swarm] git=True", joined)
            self.assertIn("completed=2/2", joined)
            self.assertEqual(load_plan(plan_path)["status"], "done")

    def test_lazy_ux_non_git_swarm_and_do_go_w_shortcuts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Deliberately NO git init — verify lazy users still get isolated Best-of-N + waves!
            (root / "app.py").write_text("VALUE = 0\n", encoding="utf-8")
            st = AgentState(cwd=str(root))
            plan = default_plan("Non-git race", ["Set VALUE = 7 in app.py"])
            tool_fn = make_tool_fn()

            def _chat(msgs, dec):
                sys_m = msgs[0]["content"]
                if "PLANNER mode" in sys_m:
                    return "1. Write greeting.txt with hello", "stop"
                card = msgs[1]["content"]
                if "Latest Tool Output:\nwrote " in card:
                    return "Done cleanly.", "stop"
                if dec.temperature is not None and dec.temperature < 0.2:
                    return "[write] app.py\nVALUE = -1\nEND", "stop"
                if "greeting.txt" in card:
                    return "[write] greeting.txt\nhello\nEND", "stop"
                return "[write] app.py\nVALUE = 7\nEND", "stop"

            def _verify(_s, _paths, w_state):
                txt = (Path(w_state.cwd) / "app.py").read_text(encoding="utf-8")
                return ("VALUE = 7" in txt), ("ok" if "VALUE = 7" in txt else "bad")

            res, summary = race_best_of_n_step(
                st,
                plan,
                plan["steps"][0],
                chat_fn=_chat,
                tool_fn=tool_fn,
                router=ModelRouter(),
                verify_fn=_verify,
                n_candidates=2,
            )
            self.assertEqual(res.status, "done")
            self.assertEqual(summary.completed_steps, 1)
            self.assertFalse((root / ".git").exists())
            self.assertIn("VALUE = 7", (root / "app.py").read_text(encoding="utf-8"))

            # Verify /do one-shot (plan + exec) and /w -> /swarm alias
            out_lines: list[str] = []
            fake_srv = type(
                "_FakeSrv",
                (),
                {
                    "base_url": "http://127.0.0.1:8080",
                    "parallel_slots": 1,
                    "check_health": lambda _s: True,
                    "ensure_tier": lambda _s, _st, t: t,
                    "set_parallel_slots": lambda _s, n: n,
                },
            )()
            sess = ReplSession(
                state=AgentState(cwd=str(root)),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                server_manager=fake_srv,
                chat_fn=_chat,
                out=type("_Out", (), {"write": lambda _s, t: out_lines.append(t), "flush": lambda _s: None})(),
            )
            self.assertTrue(sess.handle_line("/w status"))
            self.assertTrue(sess.handle_line("/do Create greeting.txt"))
            joined = "".join(out_lines)
            self.assertIn("[swarm]", joined)
            self.assertIn("[next] /exec", joined)
            self.assertEqual((root / "greeting.txt").read_text(encoding="utf-8").strip(), "hello")
            self.assertEqual(load_plan(root / "plan.json")["status"], "done")


class TestDynamicResourcesAndAutonomousSwarmTool(unittest.TestCase):
    def test_dynamic_resource_allocator_scales_with_live_pressure(self) -> None:
        from engine.hardware import VramInfo, allocate_dynamic_resources

        gib = 1024 ** 3
        v_ok = VramInfo(total_bytes=16 * gib, used_bytes=2 * gib, free_bytes=14 * gib)
        low = allocate_dynamic_resources(
            desired_workers=4,
            vram_info=v_ok,
            ram_bytes=48 * gib,
            load_1m=0.5,
            physical_cores=8,
        )
        self.assertEqual(low.pressure, "low")
        self.assertEqual(low.parallel_slots, 4)
        self.assertEqual(low.swarm_workers, 4)
        self.assertGreaterEqual(low.cpu_threads, 6)

        mod = allocate_dynamic_resources(
            desired_workers=4,
            vram_info=v_ok,
            ram_bytes=14 * gib,
            load_1m=1.0,
            physical_cores=8,
        )
        self.assertEqual(mod.pressure, "moderate")
        self.assertLessEqual(mod.swarm_workers, 2)

        high = allocate_dynamic_resources(
            desired_workers=4,
            vram_info=VramInfo(total_bytes=16 * gib, used_bytes=14 * gib, free_bytes=2 * gib),
            ram_bytes=5 * gib,
            load_1m=12.0,
            physical_cores=8,
        )
        self.assertEqual(high.pressure, "high")
        self.assertEqual(high.parallel_slots, 1)
        self.assertEqual(high.swarm_workers, 1)

        # Verify build_tier_command applies --parallel BEFORE compute_n_cpu_moe sees argv
        mgr = LlamaServerManager(tier_cmds={"caveman": "llama-server -m /tmp/m.gguf"})
        mgr.set_parallel_slots(4)
        seen_argv: list[str] = []

        def _capture_moe(_m, argv, **_kw):
            seen_argv.extend(argv)
            return (12, "mock")

        with patch("engine.server.compute_n_cpu_moe", side_effect=_capture_moe):
            built = mgr.build_tier_command("caveman")
        self.assertIn("--parallel", seen_argv)
        self.assertEqual(seen_argv[seen_argv.index("--parallel") + 1], "4")
        self.assertIn("--n-cpu-moe", built)

    def test_native_swarm_tool_dispatch_and_recursion_guard(self) -> None:
        from engine.tool_registry import TOOL_VERBS

        self.assertIn("swarm", TOOL_VERBS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            st = AgentState(cwd=str(root))

            def _chat(msgs, _dec):
                card = msgs[1]["content"]
                if "Latest Tool Output:\nwrote " in card:
                    return "Done.", "stop"
                step_line = next((ln for ln in card.splitlines() if ln.startswith("Current Step:")), card)
                fname = "x_mod.py" if "x_mod.py" in step_line else "y_mod.py"
                return f"[write] {fname}\nV = 1\nEND", "stop"

            tool_fn = make_tool_fn(chat_fn=_chat, router=ModelRouter())
            status_res = tool_fn("[tool] swarm status", st)
            self.assertIsNotNone(status_res)
            assert status_res is not None
            self.assertFalse(status_res.failed)
            self.assertIn("swarm status:", status_res.output)

            # Nested [tool] swarm inside a soldier must be blocked cleanly rather than recursing infinitely
            saw_guard: list[str] = []

            def _bad_recursive_chat(msgs, _dec):
                card = msgs[1]["content"]
                if "Latest Tool Output:" in card:
                    saw_guard.append(card)
                    return "Stopped after guard.", "stop"
                return "[tool] swarm race 2 | inner.py", "stop"

            bad_tool_fn = make_tool_fn(chat_fn=_bad_recursive_chat, router=ModelRouter())
            plan = default_plan("Recursive guard", ["Create outer.py cleanly"])
            _res, _sum = race_best_of_n_step(
                st,
                plan,
                plan["steps"][0],
                chat_fn=_bad_recursive_chat,
                tool_fn=bad_tool_fn,
                n_candidates=1,
            )
            self.assertTrue(any("recursive [tool] swarm disabled" in c for c in saw_guard))

            # Real native parallel wave triggered via [tool] swarm
            wave_res = tool_fn("[tool] swarm Create x_mod.py | Create y_mod.py", st)
            self.assertIsNotNone(wave_res)
            assert wave_res is not None
            self.assertFalse(wave_res.failed)
            self.assertIn("completed=2/2", wave_res.output)
            self.assertTrue((root / "x_mod.py").is_file())
            self.assertTrue((root / "y_mod.py").is_file())

    def test_auto_swarm_rescue_recovers_blocked_linear_step(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_git_repo(root)
            (root / "fixme.py").write_text("ANS = 0\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "fixme.py"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(root), "commit", "-m", "add fixme"], check=True, capture_output=True)

            st = AgentState(cwd=str(root))
            plan = default_plan("Fix ANS", ["Set ANS = 42 in fixme.py"])
            tool_fn = make_tool_fn()

            def _chat(msgs, dec):
                if "PLANNER" in msgs[0]["content"] or "Swarm Officer" in msgs[0]["content"]:
                    return "WINNER: 2", "stop"
                card = msgs[1]["content"]
                # Linear attempts fail intentionally (no temperature set); swarm soldier #2+ (temp >= 0.4) fixes it!
                if dec.temperature is None:
                    return "[write] fixme.py\nANS = -1\nEND", "stop"
                if "Latest Tool Output:\nwrote " in card:
                    return "Fixed fixme.py.", "stop"
                if dec.temperature < 0.2:
                    return "[write] fixme.py\nANS = -2\nEND", "stop"
                return "[write] fixme.py\nANS = 42\nEND", "stop"

            def _verify(_s, _paths, w_state):
                ok = "ANS = 42" in (Path(w_state.cwd) / "fixme.py").read_text(encoding="utf-8")
                return ok, ("ok" if ok else "wrong ANS")

            ex = StepExecutor(
                chat_fn=_chat,
                tool_fn=tool_fn,
                verify_fn=_verify,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                max_subturns=2,
                max_step_attempts=1,
                enable_auto_swarm_rescue=True,
            )
            run_res = ex.run_until_done(st, plan, backoff_seconds=0.0)
            self.assertEqual(run_res.plan_status, "done")
            self.assertIn("ANS = 42", (root / "fixme.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
