"""Unit tests for decoupled EventBus, dynamic HeartbeatRunner, auto-replan, and Rich TUI."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
from core.state import AgentState, default_plan, load_plan, save_plan
from engine import executor, heartbeat
from engine.events import EventBus, read_recent_events, tail_events
from engine.router import MODEL_XS
from engine.server import LlamaServerManager, ServerError
from ui.tui import RichUI, build_dashboard


class TestEventBus(unittest.TestCase):
    def test_emit_tail_and_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            bus = EventBus(log_path, max_log_bytes=8192)
            seen = []
            unsub = bus.subscribe(seen.append)

            e1 = bus.emit("step_start", "Starting step 1", step_id=1)
            e2 = bus.emit("step_done", "Step 1 done", step_id=1)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0].kind, "step_start")

            unsub()
            bus.emit("info", "after unsub")
            self.assertEqual(len(seen), 2)

            tailed, off = tail_events(log_path, 0)
            self.assertEqual([e.message for e in tailed], [e1.message, e2.message, "after unsub"])
            tailed2, _ = tail_events(log_path, off)
            self.assertEqual(tailed2, [])
            self.assertEqual(len(read_recent_events(log_path, limit=2)), 2)


class TestDynamicHeartbeat(unittest.TestCase):
    def test_dynamic_interval_modes(self):
        cfg = heartbeat.HeartbeatConfig(
            active_interval_s=5.0,
            idle_interval_s=180.0,
            cooldown_intervals_s=(15.0, 30.0, 60.0),
        )
        idle_plan = default_plan()
        active_plan = default_plan("Work", ["Step 1"])

        mode, iv, _ = heartbeat.compute_next_interval(
            active_plan, server_online=True, cooldown_level=0, has_checklist_tasks=False, paused=False, config=cfg
        )
        self.assertEqual((mode, iv), ("active", 5.0))

        mode, iv, _ = heartbeat.compute_next_interval(
            idle_plan, server_online=True, cooldown_level=0, has_checklist_tasks=False, paused=False, config=cfg
        )
        self.assertEqual((mode, iv), ("idle", 180.0))

        mode, iv, _ = heartbeat.compute_next_interval(
            active_plan, server_online=False, cooldown_level=1, has_checklist_tasks=False, paused=False, config=cfg
        )
        self.assertEqual((mode, iv), ("cooldown", 30.0))

        mode, iv, _ = heartbeat.compute_next_interval(
            active_plan, server_online=True, cooldown_level=0, has_checklist_tasks=False, paused=True, config=cfg
        )
        self.assertEqual(mode, "paused")

    def test_auto_replan_once_then_skip_independent_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = tmp_dir / "plan.json"
            state_path = tmp_dir / "state.md"
            hb_path = tmp_dir / "heartbeat.json"
            events_path = tmp_dir / "events.jsonl"
            summary_path = tmp_dir / "last_overnight_run.md"

            # Step 1 blocks -> replan generates Step 2 (succeeds) and Step 3 (blocks) + Step 4 (independent)
            plan = default_plan("Overnight goal", ["Edit missing.py"])
            save_plan(plan, plan_path)

            st = AgentState(cwd=str(tmp_dir))
            bus = EventBus(events_path)

            def chat_fn(msgs, dec):
                return "Completed step.", "stop"

            ex = executor.StepExecutor(
                chat_fn=chat_fn,
                tool_fn=lambda r, s: None,  # Edit missing.py fails because no tool runs
                plan_path=plan_path,
                state_path=state_path,
                max_subturns=1,
                max_step_attempts=1,
            )

            replan_calls = 0

            def replan_fn(cur_plan, blocked_step, cur_state):
                nonlocal replan_calls
                replan_calls += 1
                return ["Summarize recovery", "Edit still_missing.py", "Independent summary"]

            cfg = heartbeat.HeartbeatConfig(
                active_interval_s=0.05,
                idle_interval_s=10.0,
                max_replans=1,
                max_same_step_failures=1,
                heartbeat_path=hb_path,
                heartbeat_md_path=tmp_dir / "HEARTBEAT.md",
                control_path=tmp_dir / "control.json",
                plan_path=plan_path,
                summary_path=summary_path,
                events_path=events_path,
            )
            runner = heartbeat.HeartbeatRunner(st, ex, event_bus=bus, replan_fn=replan_fn, config=cfg)

            # Tick 1: Step 1 blocks -> auto-replans once into 3 new steps
            s1 = runner.tick()
            self.assertEqual(replan_calls, 1)
            self.assertEqual(s1.replan_count, 1)
            self.assertEqual(s1.mode, "active")

            # Tick 2: Step 2 ("Summarize recovery") succeeds
            s2 = runner.tick()
            self.assertEqual(s2.completed_steps, 1)

            # Tick 3: Step 3 ("Edit still_missing.py") blocks, replan budget exhausted -> skips to Step 4!
            s3 = runner.tick()
            self.assertIn("skipped", " ".join(ev.message for ev in bus.recent(10)))
            self.assertEqual(s3.mode, "active")

            # Tick 4: Step 4 ("Independent summary") completes
            runner.tick()
            loaded = load_plan(plan_path)
            done_instrs = [s["instruction"] for s in loaded["steps"] if s["status"] == "done"]
            self.assertIn("Summarize recovery", done_instrs)
            self.assertIn("Independent summary", done_instrs)

    def test_heartbeat_md_checklist_promotion_and_checkoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hb_md = tmp_dir / "HEARTBEAT.md"
            hb_md.write_text("# Checklist\n- [ ] Check status\n- [x] Already done\n", encoding="utf-8")

            cfg = heartbeat.HeartbeatConfig(
                active_interval_s=0.05,
                idle_interval_s=10.0,
                heartbeat_path=tmp_dir / "heartbeat.json",
                heartbeat_md_path=hb_md,
                control_path=tmp_dir / "control.json",
                plan_path=tmp_dir / "plan.json",
                summary_path=tmp_dir / "last_overnight_run.md",
                events_path=tmp_dir / "events.jsonl",
            )
            st = AgentState(cwd=str(tmp_dir))
            ex = executor.StepExecutor(
                chat_fn=lambda m, d: ("Checked.", "stop"),
                tool_fn=lambda r, s: None,
                plan_path=cfg.plan_path,
                state_path=tmp_dir / "state.md",
            )
            runner = heartbeat.HeartbeatRunner(st, ex, config=cfg)
            snap = runner.tick()
            self.assertEqual(snap.completed_steps, 1)
            self.assertEqual(snap.total_steps, 1)
            self.assertEqual(snap.mode, "idle")
            self.assertIn("- [x] Check status", hb_md.read_text(encoding="utf-8"))

    def test_server_cooldown_and_control_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan = default_plan("Work", ["Step one"])
            save_plan(plan, tmp_dir / "plan.json")

            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.check_health.return_value = False
            mgr.ensure_tier.side_effect = ServerError("server down")

            cfg = heartbeat.HeartbeatConfig(
                active_interval_s=0.05,
                idle_interval_s=0.05,
                cooldown_intervals_s=(0.05, 0.1),
                heartbeat_path=tmp_dir / "heartbeat.json",
                heartbeat_md_path=tmp_dir / "HEARTBEAT.md",
                control_path=tmp_dir / "control.json",
                plan_path=tmp_dir / "plan.json",
                summary_path=tmp_dir / "last_overnight_run.md",
                events_path=tmp_dir / "events.jsonl",
            )
            st = AgentState(cwd=str(tmp_dir), active_server_model=MODEL_XS)
            ex = executor.StepExecutor(
                chat_fn=lambda m, d: ("ok", "stop"),
                tool_fn=lambda r, s: None,
                server_manager=mgr,
                plan_path=cfg.plan_path,
                state_path=tmp_dir / "state.md",
            )
            runner = heartbeat.HeartbeatRunner(st, ex, server_manager=mgr, config=cfg)
            snap = runner.tick()
            self.assertEqual(snap.mode, "cooldown")
            self.assertFalse(snap.server_online)

            heartbeat.send_control_command("stop", control_path=cfg.control_path)
            final = runner.run_forever(max_ticks=5)
            self.assertEqual(final.mode, "stopped")
            self.assertFalse(final.running)


class TestRichTUIAndCliCommands(unittest.TestCase):
    def test_rich_dashboard_renders_cleanly_and_cli_heartbeat_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = io.StringIO()
            ui = RichUI(out=out, force_rich_live=False)

            mgr = mock.MagicMock(spec=LlamaServerManager)
            mgr.base_url = "http://127.0.0.1:8080"
            mgr.check_health.return_value = True

            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous", active_server_model=MODEL_XS)
            session = cli.ReplSession(
                state=st,
                server_manager=mgr,
                chat_fn=lambda m, d: ("Done.", "stop"),
                tool_fn=lambda r, s: None,
                plan_path=tmp_dir / "plan.json",
                state_path=tmp_dir / "state.md",
                allow_path=tmp_dir / "allow.txt",
                overnight_summary_path=tmp_dir / "last_overnight_run.md",
                out=out,
                ui=ui,
            )

            plan = default_plan("UI test", ["Step A", "Step B"])
            plan["steps"][0]["status"] = "done"
            save_plan(plan, tmp_dir / "plan.json")

            # Render Rich dashboard directly to console
            dash = build_dashboard(
                st,
                plan,
                {"running": True, "mode": "active", "interval_s": 5.0},
                session.event_bus.recent(5),
                server_online=True,
            )
            ui.console.print(dash)
            rendered = out.getvalue()
            self.assertIn("UI test", rendered)
            self.assertIn("Step A", rendered)
            self.assertIn("autonomous", rendered)

            # Slash commands: /heartbeat wake, /heartbeat 30, /heartbeat auto, /status, /bg status
            self.assertTrue(session.handle_line("/heartbeat wake"))
            self.assertTrue(session.handle_line("/heartbeat 30"))
            self.assertEqual(session.heartbeat.config.fixed_interval_s, 30.0)
            self.assertTrue(session.handle_line("/heartbeat auto"))
            self.assertIsNone(session.heartbeat.config.fixed_interval_s)
            self.assertTrue(session.handle_line("/status"))
            self.assertTrue(session.handle_line("/bg status"))

    def test_big_plan_windowing_activity_history_and_watch_navigation(self):
        from engine.events import Event
        from ui.tui import _WatchViewState, apply_watch_key

        st = AgentState(cwd="/tmp", autonomy="autonomous")
        plan = default_plan("Big Plan", [f"Step {i}" for i in range(1, 26)])
        plan["steps"][12]["status"] = "in_progress"
        events = [Event(ts=f"2026-12-19T11:00:{i:02d}+00:00", kind="tool", message=f"ev {i}") for i in range(1, 31)]

        out = io.StringIO()
        ui = RichUI(out=out, force_rich_live=False)
        dash = build_dashboard(
            st,
            plan,
            {"running": True, "mode": "active", "interval_s": 5.0},
            events,
            max_width=90,
            plan_max_rows=6,
            events_max_items=5,
            footer_hint="[focus:plan | live]",
        )
        ui.console.print(dash)
        txt = out.getvalue()
        self.assertIn("earlier step(s) above", txt)
        self.assertIn("Step 13", txt)
        self.assertIn("more step(s) below", txt)
        self.assertIn("Activity (26-30/30)", txt)
        self.assertIn("[focus:plan | live]", txt)

        view = _WatchViewState()
        apply_watch_key(view, "pgup", plan_total=25, events_total=30, plan_win=6, events_win=5)
        self.assertFalse(view.follow)
        self.assertIsNotNone(view.plan_offset)
        apply_watch_key(view, "\t", plan_total=25, events_total=30, plan_win=6, events_win=5)
        self.assertEqual(view.focus, "activity")
        apply_watch_key(view, "pgup", plan_total=25, events_total=30, plan_win=6, events_win=5)
        self.assertIsNotNone(view.events_offset)
        apply_watch_key(view, "f", plan_total=25, events_total=30, plan_win=6, events_win=5)
        self.assertTrue(view.follow)
        self.assertIsNone(view.plan_offset)
        self.assertIsNone(view.events_offset)
        apply_watch_key(view, "q", plan_total=25, events_total=30, plan_win=6, events_win=5)
        self.assertTrue(view.quit_requested)

        # Stale PID matching another user/kernel thread (PermissionError) or non-python cmdline is treated as stopped
        with mock.patch("engine.heartbeat.os.kill", side_effect=PermissionError("Operation not permitted")):
            self.assertFalse(heartbeat._is_pid_running(49))


if __name__ == "__main__":
    unittest.main()
