"""Tests for local-model leverage upgrades: diagnostic preservation, repo bootstrap, policy & loop guards."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import os

from core.policy import should_auto_approve_shell
from core.state import AgentState, default_plan, save_plan
from engine import heartbeat
from engine.adapters import make_tool_fn
from engine.context import build_state_card, build_workspace_snapshot
from engine.executor import StepExecutor
from engine.router import ModelRouter, get_tier_models, resolve_tier_name
from engine.server import LlamaServerManager


class TestDiagnosticAndWorkspaceBootstrap(unittest.TestCase):
    def test_middle_traceback_preserved_in_bounded_raw_output(self):
        top = "\n".join(f"test_case_{i} ... ok" for i in range(35))
        middle = (
            "Traceback (most recent call last):\n"
            '  File "engine/sample.py", line 42, in test_middle\n'
            "    assert x == 3\n"
            "AssertionError: expected 3 got 99\n"
        )
        bottom = "\n".join(f"other_ok_{i} ... ok" for i in range(35)) + "\nRan 71 tests in 0.12s\nFAILED (failures=1)\n"
        full_log = f"{top}\n{middle}\n{bottom}"
        self.assertGreater(len(full_log), 1200)

        plan = default_plan("Fix failure", ["Inspect failing test"])
        card = build_state_card(
            plan,
            plan["steps"][0],
            state_md="",
            latest_tool_output=full_log,
            max_tool_output_chars=550,
            target_tokens=800,
        )
        self.assertIn("[key diagnostics]", card)
        self.assertIn("engine/sample.py", card)
        self.assertIn("AssertionError: expected 3 got 99", card)
        self.assertIn("FAILED (failures=1)", card)

    def test_workspace_snapshot_populated_until_real_state_map_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir()
            (root / "tests").mkdir()
            (root / "app.py").write_text("print('hi')\n", encoding="utf-8")

            snap = build_workspace_snapshot(str(root))
            self.assertIn("core/", snap)
            self.assertIn("tests/", snap)
            self.assertIn("app.py", snap)

            plan = default_plan("Inspect repo", ["Check tests"])
            card_no_map = build_state_card(
                plan,
                plan["steps"][0],
                state_md="## Active Plan\n- ok\n\n## File & Symbol Map\n- (none)\n",
                cwd=str(root),
            )
            self.assertIn("Workspace Snapshot:", card_no_map)
            self.assertIn("app.py", card_no_map)

            card_with_map = build_state_card(
                plan,
                plan["steps"][0],
                state_md="## File & Symbol Map\n- core/state.py (AgentState)\n",
                cwd=str(root),
            )
            self.assertNotIn("Workspace Snapshot:", card_with_map)
            self.assertIn("core/state.py", card_with_map)


class TestPolicyAndAdapterErgonomics(unittest.TestCase):
    def test_autonomous_sed_readonly_and_tee_tmp_policy(self):
        self.assertTrue(should_auto_approve_shell("sed -n '1,8p;18,60p' /tmp/out.txt", "autonomous"))
        self.assertTrue(
            should_auto_approve_shell(
                "python3 -m unittest discover -s tests 2>&1 | tee /tmp/v2_run.log",
                "autonomous",
            )
        )
        self.assertFalse(should_auto_approve_shell("sed -i 's/a/b/' foo.py", "autonomous"))
        self.assertFalse(should_auto_approve_shell("sed -n '1p;w /tmp/leak' foo.py", "autonomous"))
        self.assertFalse(should_auto_approve_shell("tee workspace_file.py", "autonomous"))

    def test_tool_fn_deduplicates_and_caps_runaway_burst(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs: list[str] = []
            st = AgentState(cwd=tmp, autonomy="autonomous")
            os.environ["GIN_MAX_TOOL_ACTIONS"] = "4"
            tool_fn = make_tool_fn(allow_path=Path(tmp) / "allow.txt", log_fn=logs.append)

            dup_reply = "[tool] run pwd\n[tool] run pwd\n[tool] run pwd\n"
            res = tool_fn(dup_reply, st)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(len([ln for ln in logs if "pwd" in ln]), 1)

            burst = "\n".join(f"[tool] run echo step_{i}" for i in range(25))
            res2 = tool_fn(burst, st)
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertIn("capped at", res2.output)
            self.assertIn("tool actions", res2.output)
            self.assertIn("step_3", res2.output)
            self.assertNotIn("step_24", res2.output)


class TestExecutorLoopGuard(unittest.TestCase):
    def test_executor_repeat_failure_hint_and_escalation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            plan = default_plan("Repair step", ["Fix missing file"])
            save_plan(plan, plan_path)

            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            turns = 0

            def fake_chat(_msgs, _dec):
                nonlocal turns
                turns += 1
                if turns <= 2:
                    return "[tool] run ls nonexistent_file_xyz", "stop"
                if turns == 3:
                    return "[tool] run pwd", "stop"
                return "Checked directory.", "stop"

            def fake_tool(reply, _st):
                if "nonexistent_file_xyz" in reply:
                    return "error: ls: cannot access 'nonexistent_file_xyz': No such file or directory [exit 2]"
                if "pwd" in reply:
                    return f"{tmp_dir}\n[exit 0]"
                return None

            ex = StepExecutor(
                chat_fn=fake_chat,
                tool_fn=fake_tool,
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=5,
            )
            res = ex.run_step(st, plan, plan["steps"][0], is_final_step=True)
            self.assertEqual(res.status, "done")
            self.assertTrue(st.latched_caveman)
            scratch = "\n".join(plan.get("scratchpad") or [])
            self.assertIn("repeated identical failing action", scratch)
            self.assertIn("check path exists", scratch)


class TestEnvModelsSmartEditAndSlotLock(unittest.TestCase):
    def test_env_tier_model_overrides_and_resolve(self):
        with mock.patch.dict(
            os.environ,
            {
                "GIN_MODEL_XS": "/models/custom-xs.gguf",
                "GIN_MODEL_XL": "/models/custom-xl.gguf",
            },
            clear=False,
        ):
            models = get_tier_models()
            self.assertEqual(models["xs"], "/models/custom-xs.gguf")
            self.assertEqual(models["xl"], "/models/custom-xl.gguf")
            self.assertEqual(resolve_tier_name("/models/custom-xs.gguf"), "xs")
            self.assertEqual(resolve_tier_name("custom-xl.gguf"), "xl")

            router = ModelRouter()
            mgr = LlamaServerManager()
            self.assertEqual(router.tier_models["xs"], "/models/custom-xs.gguf")
            self.assertEqual(mgr.tier_models["xl"], "/models/custom-xl.gguf")

    def test_smart_edit_whitespace_rescue_and_nearest_lines_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            target = tmp_dir / "sample.py"
            target.write_text(
                "def compute_value(x):   \n"
                "    total = x + 1\n"
                "    return total\n",
                encoding="utf-8",
            )
            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            tool_fn = make_tool_fn(allow_path=tmp_dir / "allow.txt")

            # Trailing-space mismatch on line 1 rescues uniquely!
            edit_trailing = (
                "[edit] sample.py\n"
                "[find]\n"
                "def compute_value(x):\n"
                "    total = x + 1\n"
                "[replace]\n"
                "def compute_value(x):\n"
                "    total = x + 2\n"
                "END"
            )
            res = tool_fn(edit_trailing, st)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertFalse(res.failed)
            self.assertIn("whitespace-normalized", res.output)
            self.assertIn("total = x + 2", target.read_text(encoding="utf-8"))

            # Real content typo includes closest numbered lines directly
            edit_miss = (
                "[edit] sample.py\n"
                "[find]\n"
                "def compute_value(y):\n"
                "    total = y + 999\n"
                "[replace]\n"
                "def compute_value(y):\n"
                "    total = y\n"
                "END"
            )
            res2 = tool_fn(edit_miss, st)
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertTrue(res2.failed)
            self.assertIn("[find] not found", res2.output)
            self.assertIn("closest lines near sample.py:", res2.output)
            self.assertIn("1: def compute_value(x):", res2.output)

    def test_foreground_slot_lock_defers_headless_heartbeat_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = heartbeat.HeartbeatConfig(
                active_interval_s=5.0,
                heartbeat_path=tmp_dir / "heartbeat.json",
                heartbeat_md_path=tmp_dir / "HEARTBEAT.md",
                control_path=tmp_dir / "control.json",
                plan_path=tmp_dir / "plan.json",
                summary_path=tmp_dir / "last_overnight_run.md",
                events_path=tmp_dir / "events.jsonl",
            )
            save_plan(default_plan("BG goal", ["Step 1"]), cfg.plan_path)
            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.check_health.return_value = True
            ex = mock.MagicMock()

            runner = heartbeat.HeartbeatRunner(
                AgentState(cwd=str(tmp_dir)),
                ex,
                server_manager=mgr,
                config=cfg,
                headless=True,
            )
            with heartbeat.acquire_foreground_slot(cfg.resolved_slot_lock_path):
                snap = runner.tick()
            self.assertEqual(snap.reason, "foreground turn active")
            ex.run_step.assert_not_called()
            self.assertFalse(heartbeat.is_foreground_slot_busy(cfg.resolved_slot_lock_path))


if __name__ == "__main__":
    unittest.main()
