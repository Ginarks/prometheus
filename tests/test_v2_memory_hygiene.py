"""Tests for KV-cache prefix stability, empty recall handling, and tool_patterns pruning."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import AgentState
from engine import cli_helpers, memory_ops, repl_turns
from engine.remote import sanitize_messages_for_remote
from scripts import doctor


class _DummyWorker:
    def __init__(self) -> None:
        import threading

        self.cancel_event = threading.Event()


class _DummyRouter:
    ctx_limit = 32768

    def route(self, state, **kwargs):
        from engine.router import RouteDecision

        return RouteDecision(tier="xs", model="test-model", wrap_up=False, reason="test", use_tools=True)


class _DummySession:
    def __init__(self, cwd: str, state_path: Path, online_mode: str) -> None:
        self.state = AgentState(cwd=cwd)
        self.state_path = state_path
        self.online_mode = online_mode
        self.route_mode = "auto"
        self.prev_route_mode = "auto"
        self.max_chat_subturns = 4
        self.ctx_compact_pct = 85
        self.verbose = False
        self.worker = _DummyWorker()
        self.router = _DummyRouter()
        self.calls: list[list[dict]] = []
        self._stream_filter = None
        self.async_term = None

    def _println(self, _text: str = "") -> None:
        return None

    def save_session_state(self) -> None:
        return None

    def chat_fn(self, msgs, _decision):
        self.calls.append([dict(m) for m in msgs])
        return f"ack turn {len(self.calls)}", "stop"

    def tool_fn(self, _reply, _state):
        return None


class TestKvCacheAndMemoryHygiene(unittest.TestCase):
    def test_msgs0_and_history_prefix_identical_across_turns_all_modes(self) -> None:
        for mode in ("offline", "hybrid", "online"):
            with self.subTest(online_mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "PROMETHEUS.md").write_text("Always verify with unit tests.\n", encoding="utf-8")
                db_p = root / "memory.db"
                mem_md = root / "memory.md"
                mem_md.write_text("# legacy\n- should stay out of msgs0\n", encoding="utf-8")
                state_md = root / "state.md"
                state_md.write_text("## Active Plan\n- initial goal\n\n## File & Symbol Map\n- engine/app.py\n", encoding="utf-8")

                memory_ops.native_remember("decision | cache | Prefer static prefix", db_path=db_p)
                for _ in range(3):
                    memory_ops.track_tool_outcome("read", "error: enoent", "error: missing.py", db_path=db_p)

                with (
                    mock.patch.object(memory_ops, "MEMORY_DB_PATH", db_p),
                    mock.patch.object(memory_ops, "MEM_PATH", mem_md),
                    mock.patch.object(memory_ops, "STATE_PATH", state_md),
                ):
                    sess = _DummySession(cwd=str(root), state_path=state_md, online_mode=mode)

                    repl_turns._run_chat_turn_impl(sess, "turn 1 inspect cache prefix")
                    sys0_t1 = sess.calls[0][0]["content"]
                    turn1_snapshot = [dict(m) for m in sess.state.msgs]

                    # Mutate dynamic stores between turns to prove msgs[0] and prior history stay frozen.
                    memory_ops.native_remember("fact | dynamic | turn2 new memory item", db_path=db_p)
                    state_md.write_text("## Active Plan\n- mutated plan step\n\n## File & Symbol Map\n- changed.py\n", encoding="utf-8")
                    memory_ops.track_tool_outcome("shell", "error: fail", "error: dynamic fail", db_path=db_p)

                    repl_turns._run_chat_turn_impl(sess, "turn 2 check dynamic memory item")
                    sys0_t2 = sess.calls[1][0]["content"]
                    self.assertEqual(sys0_t1, sys0_t2)
                    self.assertEqual(sess.state.msgs[: len(turn1_snapshot)], turn1_snapshot)

                    repl_turns._run_chat_turn_impl(sess, "turn 3 verify zero rewrite")
                    sys0_t3 = sess.calls[2][0]["content"]
                    self.assertEqual(sys0_t1, sys0_t3)

                    self.assertIn("Always verify with unit tests.", sys0_t1)
                    self.assertNotIn("should stay out of msgs0", sys0_t1)
                    self.assertNotIn("tool analytics", sys0_t1)
                    self.assertNotIn("(last:", sys0_t1)
                    self.assertIn("# recalled memories (FTS5)", sess.calls[1][3]["content"])

    def test_empty_recall_injects_zero_boilerplate_all_modes(self) -> None:
        self.assertTrue(memory_ops.is_empty_recall_result(""))
        self.assertTrue(memory_ops.is_empty_recall_result("(no memory matches for: xyz)"))
        self.assertTrue(memory_ops.is_empty_recall_result("no matching rows"))
        self.assertTrue(memory_ops.is_empty_recall_result("error: missing search terms"))
        self.assertFalse(memory_ops.is_empty_recall_result("- [fact/global]: real match"))

        for mode in ("offline", "hybrid", "online"):
            with self.subTest(online_mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                db_p = root / "memory.db"
                state_md = root / "state.md"
                for _ in range(3):
                    memory_ops.track_tool_outcome("shell", "error: fail", "error: noisy pattern", db_path=db_p)

                with (
                    mock.patch.object(memory_ops, "MEMORY_DB_PATH", db_p),
                    mock.patch.object(memory_ops, "STATE_PATH", state_md),
                ):
                    sess = _DummySession(cwd=str(root), state_path=state_md, online_mode=mode)
                    repl_turns._run_chat_turn_impl(sess, "completely unmatched gibberish qzxv")
                    sent_user = sess.calls[0][1]["content"]
                    self.assertEqual(sent_user, "completely unmatched gibberish qzxv")
                    self.assertNotIn("no memory matches", sent_user)
                    self.assertNotIn("[pattern]", sent_user)
                    self.assertNotIn("# recalled memories", sent_user)

    def test_no_ticking_timestamps_analytics_or_memory_md_in_msgs0_and_remote_strip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_p = root / "memory.db"
            mem_md = root / "memory.md"
            state_md = root / "state.md"
            mem_md.write_text("# User\n- Secret legacy memory.md note\n", encoding="utf-8")
            (root / "AGENTS.md").write_text("Repo rule: keep prompts static.\n", encoding="utf-8")
            memory_ops.native_remember("fact | secret | private FTS5 secret hint", db_path=db_p)
            for _ in range(4):
                memory_ops.track_tool_outcome("read", "error: missing", "error: missing.txt", db_path=db_p)

            with (
                mock.patch.object(memory_ops, "MEMORY_DB_PATH", db_p),
                mock.patch.object(memory_ops, "MEM_PATH", mem_md),
                mock.patch.object(memory_ops, "STATE_PATH", state_md),
            ):
                sys_prompt = cli_helpers.build_chat_system_prompt("secret", str(root))
                self.assertIn("Repo rule: keep prompts static.", sys_prompt)
                self.assertNotIn("# memory.md", sys_prompt)
                self.assertNotIn("Secret legacy memory.md note", sys_prompt)
                self.assertNotIn("# tool analytics", sys_prompt)
                self.assertNotIn("uses,", sys_prompt)
                self.assertNotIn("(last:", sys_prompt)
                self.assertNotIn("s ago", sys_prompt)

                default_mem_sys = memory_ops.build_memory_system_prompt(
                    "Base",
                    "secret",
                    mem_path=mem_md,
                    state_path=state_md,
                    db_path=db_p,
                )
                self.assertNotIn("# memory.md", default_mem_sys)
                self.assertNotIn("# tool analytics", default_mem_sys)
                self.assertNotIn("(last:", default_mem_sys)

                turn_ctx = memory_ops.build_turn_memory_context("secret", cwd=str(root), state_path=state_md, db_path=db_p)
                cleaned, _ = sanitize_messages_for_remote(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"hello\n\n{turn_ctx}"}],
                    strip_memories=True,
                )
                self.assertNotIn("private FTS5 secret hint", cleaned[1]["content"])

    def test_tool_patterns_pruning_stale_excess_throttling_and_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "memory.db"
            conn = memory_ops._open_memory_db(db_p)
            now_utc = datetime.now(timezone.utc)
            old_iso = (now_utc - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S")
            old_sql = (now_utc - timedelta(days=60)).strftime("%Y-%m-%d %H:%M:%S")

            conn.execute(
                "INSERT INTO memories (kind, scope, key_text, content, content_hash) VALUES ('fact', 'global', 'k', 'keep me', 'h1')"
            )
            for i in range(10):
                ts = old_iso if i % 2 == 0 else old_sql
                conn.execute(
                    "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, 'ok', ?, ?, ?)",
                    ("read", f"stale_{i}", 1, ts),
                )
            for i in range(30):
                ts = (now_utc - timedelta(minutes=30 - i)).strftime("%Y-%m-%dT%H:%M:%S")
                cnt = 5 if i == 29 else 1
                conn.execute(
                    "INSERT INTO tool_patterns (tool, outcome, signature, count, created_at) VALUES (?, 'ok', ?, ?, ?)",
                    ("shell", f"recent_{i}", cnt, ts),
                )
            conn.commit()
            conn.close()

            res = memory_ops.prune_tool_patterns(max_age_days=30, max_rows=15, db_path=db_p)
            self.assertEqual(res["deleted_stale"], 10)
            self.assertEqual(res["deleted_excess"], 15)
            self.assertEqual(res["remaining"], 15)

            c2 = sqlite3.connect(str(db_p))
            sigs = {r[0] for r in c2.execute("SELECT signature FROM tool_patterns").fetchall()}
            mem_cnt = int(c2.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            c2.close()
            self.assertEqual(mem_cnt, 1)
            self.assertIn("recent_29", sigs)
            self.assertNotIn("recent_0", sigs)
            self.assertNotIn("stale_0", sigs)

            # Verify throttled auto-pruning in track_tool_outcome honors TOOL_PATTERN_MAX_ROWS cap.
            db_throttle = Path(tmp) / "throttle.db"
            memory_ops._PRUNED_DB_PATHS.clear()
            with (
                mock.patch.object(memory_ops, "TOOL_PATTERN_MAX_ROWS", 10),
                mock.patch.object(memory_ops, "TOOL_PATTERN_PRUNE_EVERY", 25),
            ):
                # Write 1 triggers first-open prune and resets counter; next 25 writes trigger periodic prune.
                for i in range(26):
                    memory_ops.track_tool_outcome("ls", "ok", f"sig_{i}", db_path=db_throttle)
                c3 = sqlite3.connect(str(db_throttle))
                pat_cnt = int(c3.execute("SELECT COUNT(*) FROM tool_patterns").fetchone()[0])
                c3.close()
                self.assertEqual(pat_cnt, 10)

            with (
                mock.patch.object(doctor, "detect_vram", return_value=None),
                mock.patch.object(memory_ops, "MEMORY_DB_PATH", db_p),
                mock.patch.object(memory_ops, "TOOL_PATTERN_MAX_ROWS", 10),
            ):
                _, items = doctor.collect_doctor_checks(check_server=False)
                mem_item = next(it for it in items if it[1] == "Memory DB")
                self.assertEqual(mem_item[0], "warn")
                self.assertIn("--prune", mem_item[2])


if __name__ == "__main__":
    unittest.main()
