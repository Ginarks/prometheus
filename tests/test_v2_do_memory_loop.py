"""Tests for Pass 2: /do verified_trajectories + memories read loop, [pattern] capping, and KV stability."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import AgentState, save_plan
from engine import context, executor, memory_ops, trace_log
from engine.remote import sanitize_messages_for_remote


class TestDoMemoryLoopAndPatternCap(unittest.TestCase):
    def test_recall_verified_trajectories_ranking_filtering_and_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_db = root / "missing.db"
            self.assertEqual(trace_log.recall_verified_trajectories(missing_db, "parser bug"), "")
            self.assertFalse(missing_db.exists())

            # Non-colliding DB without verified_trajectories table
            traces_only = root / "plastic_only.db"
            c0 = sqlite3.connect(str(traces_only))
            c0.execute("CREATE TABLE traces (id INTEGER PRIMARY KEY, prompt TEXT)")
            c0.commit()
            c0.close()
            self.assertEqual(trace_log.recall_verified_trajectories(traces_only, "parser"), "")

            # Invalid/corrupt SQLite file returns "" gracefully
            bad_db = root / "corrupt.db"
            bad_db.write_text("not sqlite bytes", encoding="utf-8")
            self.assertEqual(trace_log.recall_verified_trajectories(bad_db, "parser"), "")

            # Full verified_trajectories ranking + verified=0 filtering + no raw dump leak
            db_p = root / "traces.db"
            conn = trace_log.open_traces_db(db_p)
            diag_json = json.dumps([
                {"verb": "read", "action": "read: parser.py", "outcome": "ok"},
                {"verb": "edit", "action": "edit: deduplicate sorted ports", "outcome": "ok"},
            ])
            conn.execute(
                """
                INSERT INTO verified_trajectories
                    (schema_version, trace_hash, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, timestamp, repo_context)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    1,
                    "h_unverified",
                    "s1",
                    "cmd: pytest test_parser.py\nAssertionError parse_ports failed",
                    diag_json,
                    "edit: should NEVER appear because verified=0",
                    "RAW_DUMP_UNVERIFIED_XYZ",
                    0,
                    "2026-12-25T10:00:00Z",
                    json.dumps({"repo": "prom_live_test", "langs": ["py"]}),
                ),
            )
            conn.execute(
                """
                INSERT INTO verified_trajectories
                    (schema_version, trace_hash, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, timestamp, repo_context)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    1,
                    "h_other",
                    "s1",
                    "cmd: cargo test\nlexer panic on unicode",
                    json.dumps([{"verb": "edit", "action": "edit: lexer.rs", "outcome": "ok"}]),
                    "edit: handle char boundaries in lexer.rs",
                    "RAW_DUMP_OTHER_XYZ",
                    1,
                    "2026-12-25T10:01:00Z",
                    json.dumps({"repo": "rust_app", "langs": ["rs"]}),
                ),
            )
            conn.execute(
                """
                INSERT INTO verified_trajectories
                    (schema_version, trace_hash, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, timestamp, repo_context)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    1,
                    "h_match",
                    "s2",
                    "cmd: python3 -m unittest test_parser.py\nAssertionError parse_ports range",
                    diag_json,
                    "edit: deduplicate and sort port ranges in parser.py",
                    "RAW_TRACE_OUTPUT_SHOULD_NOT_APPEAR",
                    1,
                    "2026-12-25T10:02:00Z",
                    json.dumps({"repo": "prom_live_test", "langs": ["py"]}),
                ),
            )
            conn.commit()
            conn.close()

            out = trace_log.recall_verified_trajectories(
                db_p,
                query="fix parse_ports range in test_parser.py",
                repo_context="/tmp/prom_live_test",
                limit=3,
                max_chars=700,
            )
            self.assertIn("deduplicate and sort port ranges", out)
            self.assertNotIn("should NEVER appear", out)
            self.assertNotIn("RAW_TRACE_OUTPUT_SHOULD_NOT_APPEAR", out)
            self.assertLessEqual(len(out), 700)
            self.assertTrue(out.startswith("- [fix] prob:"))

    def test_do_step_executor_and_state_card_keep_msgs0_static_and_strip_non_tee(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "prom_live_test"
            proj.mkdir()
            (proj / "parser.py").write_text("def parse_ports(s):\n    return []\n", encoding="utf-8")

            mem_db = root / "memory.db"
            tr_db = root / "traces.db"
            state_md = root / "state.md"
            plan_p = root / "plan.json"

            memory_ops.native_remember(
                "decision | parser | parse_ports must expand hyphenated ranges and sort unique ints",
                db_path=mem_db,
            )
            conn = trace_log.open_traces_db(tr_db)
            conn.execute(
                """
                INSERT INTO verified_trajectories
                    (schema_version, trace_hash, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, timestamp, repo_context)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    1,
                    "h_p1",
                    "s1",
                    "unittest test_parser parse_ports range error",
                    json.dumps([{"verb": "edit", "action": "edit: parser.py", "outcome": "ok"}]),
                    "edit: expand dash ranges via range(a, b+1) and sorted(set(...))",
                    "[FAIL] trace output",
                    "2026-12-25T11:00:00Z",
                    json.dumps({"repo": "prom_live_test", "langs": ["py"]}),
                ),
            )
            conn.commit()
            conn.close()

            plan = {
                "goal": "Fix parse_ports range parsing in parser.py",
                "cwd": str(proj),
                "current_step": 1,
                "steps": [
                    {"id": 1, "instruction": "Inspect parser.py for parse_ports range bug", "status": "pending", "attempts": 0},
                    {"id": 2, "instruction": "Fix parse_ports range expansion in parser.py", "status": "pending", "attempts": 0},
                    {"id": 3, "instruction": "Verify parse_ports tests in parser.py", "status": "pending", "attempts": 0},
                ],
                "scratchpad": [],
            }
            save_plan(plan, plan_p)

            seen_msgs: list[list[dict]] = []

            def _chat(msgs, _dec):
                seen_msgs.append([dict(m) for m in msgs])
                return "done step cleanly", "stop"

            def _tool(_reply, _st):
                return None

            with (
                mock.patch.object(memory_ops, "MEMORY_DB_PATH", mem_db),
                mock.patch.dict(os.environ, {"GIN_TRACES_DB": str(tr_db)}, clear=False),
            ):
                ex = executor.StepExecutor(
                    chat_fn=_chat,
                    tool_fn=_tool,
                    verify_fn=lambda _st, _ed, _s: (True, "ok"),
                    plan_path=plan_p,
                    state_path=state_md,
                    auto_test_affected=False,
                    enable_static_lint=False,
                    enable_diff_critic=False,
                )
                st = AgentState(cwd=str(proj))
                res = ex.run_until_done(st, plan, backoff_seconds=0.0, summary_path=root / "summary.md")

            self.assertEqual(res.plan_status, "done")
            self.assertGreaterEqual(len(seen_msgs), 3)
            sys0 = seen_msgs[0][0]["content"]
            for call_msgs in seen_msgs[1:]:
                self.assertEqual(call_msgs[0]["content"], sys0)

            card1 = seen_msgs[0][1]["content"]
            self.assertIn("Recalled Memories:", card1)
            self.assertIn("Verified Past Fixes:", card1)
            self.assertIn("expand hyphenated ranges", card1)
            self.assertIn("sorted(set(...))", card1)
            self.assertNotIn("Recalled Memories:", sys0)
            self.assertNotIn("Verified Past Fixes:", sys0)

            # Combined retrieved section budget <= 1200 chars and wrap_up omits retrieved sections
            big_mem = "- " + ("m" * 450)
            big_traj = "- [fix] " + ("t" * 650)
            bounded_card = context.build_state_card(
                plan,
                plan["steps"][0],
                state_path=state_md,
                cwd=str(proj),
                target_tokens=1500,
                recalled_memories=big_mem,
                recalled_trajectories=big_traj,
            )
            self.assertIn("Recalled Memories:", bounded_card)
            self.assertIn("Verified Past Fixes:", bounded_card)

            wrap_card = context.build_state_card(
                plan,
                plan["steps"][0],
                state_path=state_md,
                cwd=str(proj),
                wrap_up=True,
                memory_db_path=mem_db,
                traces_db_path=tr_db,
            )
            self.assertNotIn("Recalled Memories:", wrap_card)
            self.assertNotIn("Verified Past Fixes:", wrap_card)

            # Non-TEE remote sanitization strips Recalled Memories and Verified Past Fixes while keeping Goal/Scratchpad
            cleaned, red_cnt = sanitize_messages_for_remote(seen_msgs[0], strip_memories=True)
            self.assertGreaterEqual(red_cnt, 2)
            self.assertIn("Goal: Fix parse_ports", cleaned[1]["content"])
            self.assertNotIn("Recalled Memories:", cleaned[1]["content"])
            self.assertNotIn("Verified Past Fixes:", cleaned[1]["content"])
            self.assertNotIn("expand hyphenated ranges", cleaned[1]["content"])

            tee_allowed, _ = sanitize_messages_for_remote(seen_msgs[0], strip_memories=False)
            self.assertIn("Recalled Memories:", tee_allowed[1]["content"])
            self.assertIn("Verified Past Fixes:", tee_allowed[1]["content"])

    def test_pattern_warnings_capping_stale_suppression_and_empty_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "memory.db"
            conn = memory_ops._open_memory_db(db_p)
            now_utc = datetime.now(timezone.utc)
            err_ts = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
            newer_ok_ts = (now_utc - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
            stale_ts = (now_utc - timedelta(days=12)).strftime("%Y-%m-%d %H:%M:%S")

            long_sig = "error: Target block mismatch in very/long/path " + ("x" * 200)
            conn.execute(
                "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, ?, ?, ?, ?)",
                ("edit", "error", long_sig, 33, err_ts),
            )
            # Recent successful edit supersedes the older edit failure streak
            conn.execute(
                "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, ?, ?, ?, ?)",
                ("edit", "ok", "edited file cleanly", 4, newer_ok_ts),
            )
            # Old (>7 days) shell streak should also be ignored
            conn.execute(
                "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, ?, ?, ?, ?)",
                ("shell", "error", "exit 1 old test failure", 19, stale_ts),
            )
            conn.commit()
            conn.close()

            self.assertEqual(memory_ops.get_pattern_warnings(limit=5, db_path=db_p), [])

            # Active unrecovered patterns are strictly capped to <= 3 lines and <= 240 chars total
            c2 = memory_ops._open_memory_db(db_p)
            for idx in range(4):
                c2.execute(
                    "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, ?, ?, ?, ?)",
                    (f"tool{idx}", "error", f"failure line {idx} " + ("abc " * 40), 10 - idx, err_ts),
                )
            c2.commit()
            c2.close()

            warnings = memory_ops.get_pattern_warnings(limit=5, db_path=db_p)
            self.assertGreaterEqual(len(warnings), 1)
            self.assertLessEqual(len(warnings), 3)
            self.assertLessEqual(len("\n".join(warnings)), 240)
            self.assertTrue(all("\n" not in w for w in warnings))

            # Empty native_recall must NOT append [pattern] warnings
            memory_ops.native_remember("fact | alpha | completely different topic", db_path=db_p)
            no_hit = memory_ops.native_recall("unmatched_token_zz9", db_path=db_p)
            self.assertTrue(no_hit.startswith("(no memory matches"))
            self.assertNotIn("[pattern]", no_hit)


if __name__ == "__main__":
    unittest.main()
