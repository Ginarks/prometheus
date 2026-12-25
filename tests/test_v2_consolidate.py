"""Tests for Pass 3 offline symbolic consolidation (`engine/consolidate.py`)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import AgentState
from engine import consolidate, hooks, memory_ops, trace_log
from scripts import doctor


class _RespCtx:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _seed_trace(db_path: Path, *, trace_hash: str, problem: str, final_fix: str, repo: str = "proj") -> None:
    conn = trace_log.open_traces_db(db_path)
    conn.execute(
        """
        INSERT INTO verified_trajectories
            (schema_version, trace_hash, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, timestamp, repo_context)
        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            1,
            trace_hash,
            "s1",
            problem,
            json.dumps([{"verb": "edit", "action": final_fix, "outcome": "ok"}]),
            final_fix,
            "[FAIL]\ntrace\n[PASS]\nok",
            "2026-12-25T12:00:00Z",
            json.dumps({"repo": repo, "langs": ["py"]}),
        ),
    )
    conn.commit()
    conn.close()


class TestOfflineSymbolicConsolidation(unittest.TestCase):
    def test_idempotency_dry_run_and_read_only_traces_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            proj.mkdir()
            mem_db = root / "memory.db"
            tr_db = root / "traces.db"

            memory_ops.native_remember("fact | env | Use Python 3.14 virtualenv in .venv", db_path=mem_db)
            memory_ops.native_remember("fact | env | Always run inside .venv Python 3.14", db_path=mem_db)
            memory_ops.native_remember("fact | unique | Separate unique fact preserved", db_path=mem_db)
            _seed_trace(
                tr_db,
                trace_hash="th1",
                problem="unittest parse_ports failed on hyphen range",
                final_fix="edit: expand hyphen ranges and deduplicate sorted ports",
                repo="proj",
            )

            tr_before = tr_db.read_bytes()
            mem_before = mem_db.read_bytes()
            lessons_path = proj / ".prometheus" / "lessons.md"

            c_mem = sqlite3.connect(str(mem_db))
            ids = [r[0] for r in c_mem.execute("SELECT id FROM memories ORDER BY id ASC").fetchall()]
            c_mem.close()

            llm_json = {
                "lesson_candidates": [
                    {
                        "repo": "proj",
                        "lesson": "Expand hyphen ranges with range(a, b+1) and sorted(set(...)) when parsing port specs",
                        "source_ids": [1],
                    }
                ],
                "memory_merges": [
                    {
                        "keep_id": ids[0],
                        "drop_ids": [ids[1]],
                        "merged_kind": "fact",
                        "merged_key": "env",
                        "merged_content": "Always run project commands using the Python 3.14 .venv virtualenv",
                    }
                ],
            }
            resp_bytes = json.dumps({"choices": [{"message": {"content": json.dumps(llm_json)}}]}).encode("utf-8")

            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                mock.patch("engine.consolidate.urllib.request.urlopen", return_value=_RespCtx(resp_bytes)) as m_open,
            ):
                rep_dry = consolidate.run_consolidation(
                    repo_path=proj,
                    memory_db_path=mem_db,
                    traces_db_path=tr_db,
                    dry_run=True,
                )

            self.assertEqual(m_open.call_count, 1)
            self.assertTrue(rep_dry.dry_run)
            self.assertEqual(rep_dry.new_trajectories, 1)
            self.assertEqual(rep_dry.lessons_added, 1)
            self.assertEqual(rep_dry.memories_merged, 1)
            self.assertFalse(lessons_path.exists())
            self.assertEqual(tr_db.read_bytes(), tr_before)
            # Only ensure_consolidation_schema creates empty table; memories rows untouched
            c_chk = sqlite3.connect(str(mem_db))
            self.assertEqual(c_chk.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 3)
            self.assertEqual(c_chk.execute("SELECT COUNT(*) FROM consolidation_state").fetchone()[0], 0)
            c_chk.close()
            _ = mem_before

            # Real consolidation run
            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                mock.patch("engine.consolidate.urllib.request.urlopen", return_value=_RespCtx(resp_bytes)) as m_apply,
            ):
                rep1 = consolidate.run_consolidation(
                    repo_path=proj,
                    memory_db_path=mem_db,
                    traces_db_path=tr_db,
                    dry_run=False,
                )
            self.assertEqual(m_apply.call_count, 1)
            self.assertEqual(rep1.lessons_added, 1)
            self.assertEqual(rep1.memories_merged, 1)
            self.assertTrue(Path(rep1.backup_path).is_file())
            self.assertEqual(tr_db.read_bytes(), tr_before)

            # Verify FTS5 & memories stay in sync and unique fact preserved
            c_after = sqlite3.connect(str(mem_db))
            mem_cnt = c_after.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            fts_cnt = c_after.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
            matched = c_after.execute(
                "SELECT m.content FROM memories_fts JOIN memories m ON m.id=memories_fts.rowid WHERE memories_fts MATCH 'virtualenv'"
            ).fetchall()
            uniq = c_after.execute("SELECT content FROM memories WHERE key_text='unique'").fetchone()
            c_after.close()
            self.assertEqual(mem_cnt, 2)
            self.assertEqual(fts_cnt, 2)
            self.assertEqual(len(matched), 1)
            self.assertIn("Python 3.14 .venv", matched[0][0])
            self.assertIsNotNone(uniq)

            # Immediate second run is an idempotent no-op (0 LLM calls, 0 edits)
            with mock.patch("engine.consolidate.urllib.request.urlopen") as m_noop:
                rep2 = consolidate.run_consolidation(
                    repo_path=proj,
                    memory_db_path=mem_db,
                    traces_db_path=tr_db,
                    dry_run=False,
                )
            m_noop.assert_not_called()
            self.assertEqual(rep2.new_trajectories, 0)
            self.assertEqual(rep2.lessons_added, 0)
            self.assertEqual(rep2.memories_merged, 0)
            self.assertFalse(rep2.llm_called)

    def test_lessons_cap_and_length_enforced_with_skip_if_full(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            proj.mkdir()
            mem_db = root / "memory.db"
            tr_db = root / "traces.db"

            # Pre-fill 11 existing lessons (leaving exactly 1 free slot out of 12)
            for i in range(11):
                self.assertTrue(hooks.record_project_lesson(proj, f"Existing rule #{i}", max_entries=12, skip_if_full=True))

            _seed_trace(tr_db, trace_hash="t_cap", problem="p", final_fix="f", repo="proj")
            long_rule = "New rule A: " + ("x" * 260)
            llm_json = {
                "lesson_candidates": [
                    {"repo": "proj", "lesson": long_rule, "source_ids": [1]},
                    {"repo": "proj", "lesson": "Existing rule #0", "source_ids": [1]},
                    {"repo": "proj", "lesson": "New rule B exceeding 12 cap", "source_ids": [1]},
                ],
                "memory_merges": [],
            }
            resp_bytes = json.dumps({"choices": [{"message": {"content": json.dumps(llm_json)}}]}).encode("utf-8")

            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                mock.patch("engine.consolidate.urllib.request.urlopen", return_value=_RespCtx(resp_bytes)),
            ):
                rep = consolidate.run_consolidation(repo_path=proj, memory_db_path=mem_db, traces_db_path=tr_db)

            self.assertEqual(rep.lessons_added, 1)
            self.assertEqual(rep.lessons_skipped_cap, 1)
            bullets = [
                ln.strip()
                for ln in (proj / ".prometheus" / "lessons.md").read_text(encoding="utf-8").splitlines()
                if ln.strip().startswith("- ")
            ]
            self.assertEqual(len(bullets), 12)
            self.assertEqual(bullets[0], "- Existing rule #0")
            self.assertLessEqual(len(bullets[-1]), 222)  # "- " + 220 chars
            self.assertNotIn("- New rule B exceeding 12 cap", bullets)

    def test_missing_traces_offline_error_json_fallback_and_cli_slash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            proj.mkdir()
            mem_db = root / "memory.db"
            missing_tr = root / "does_not_exist.db"

            # Missing traces.db with < 2 memories completes cleanly with 0 LLM calls
            rep_empty = consolidate.run_consolidation(repo_path=proj, memory_db_path=mem_db, traces_db_path=missing_tr)
            self.assertEqual(rep_empty.new_trajectories, 0)
            self.assertFalse(missing_tr.exists())

            # traces_db present -> unreachable local server raises clean ConsolidationError (never falls back to remote)
            _seed_trace(missing_tr, trace_hash="t_off", problem="err", final_fix="fix", repo="proj")
            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": ""}),
                mock.patch("engine.consolidate.urllib.request.urlopen", side_effect=OSError("connection refused")),
            ):
                with self.assertRaises(consolidate.ConsolidationError) as ctx:
                    consolidate.run_consolidation(repo_path=proj, memory_db_path=mem_db, traces_db_path=missing_tr)
                self.assertIn("unreachable", str(ctx.exception))

            # Doctor reports unconsolidated new count
            with (
                mock.patch.object(doctor, "detect_vram", return_value=None),
                mock.patch.object(doctor, "MEMORY_DB_PATH", mem_db, create=True),
                mock.patch("engine.memory_ops.MEMORY_DB_PATH", mem_db),
                mock.patch.dict(os.environ, {"GIN_TRACES_DB": str(missing_tr)}, clear=False),
            ):
                _ok, items = doctor.collect_doctor_checks(check_server=False)
            tr_item = next(it for it in items if it[1] == "Traces")
            self.assertIn("1 new -> /consolidate", tr_item[2])

            # Test HTTP 400 reasoning_effort -> json_schema -> json_object fallback + interactive /consolidate
            seen_payloads: list[dict] = []
            ok_json = {"lesson_candidates": [{"repo": "proj", "lesson": "Always assert exit 0", "source_ids": [1]}], "memory_merges": []}
            resp_ok = json.dumps({"choices": [{"message": {"content": json.dumps(ok_json)}}]}).encode("utf-8")

            def _fake_open(req, timeout=90.0):
                p = json.loads(req.data.decode("utf-8"))
                seen_payloads.append(p)
                if "reasoning_effort" in p:
                    raise urllib.error.HTTPError(req.full_url, 400, "Bad", {}, io.BytesIO(b"unknown reasoning_effort"))
                if isinstance(p.get("response_format"), dict) and p["response_format"].get("type") == "json_schema":
                    raise urllib.error.HTTPError(req.full_url, 422, "Unproc", {}, io.BytesIO(b"unsupported json_schema"))
                return _RespCtx(resp_ok)

            from cli import ReplSession, main as cli_main

            sess = ReplSession(
                state=AgentState(cwd=str(proj)),
                headless=True,
                chat_fn=lambda _m, _d: ("ok", "stop"),
                sessions_dir=root / "sess",
                settings_path=root / "settings.json",
                events_path=root / "events.jsonl",
                plan_path=root / "plan.json",
                heartbeat_path=root / "hb.json",
            )
            msgs0_before = sess.state.msgs[0]["content"]
            try:
                with (
                    mock.patch("engine.memory_ops.MEMORY_DB_PATH", mem_db),
                    mock.patch.dict(os.environ, {"GIN_TRACES_DB": str(missing_tr)}, clear=False),
                    mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                    mock.patch("engine.consolidate.urllib.request.urlopen", side_effect=_fake_open),
                ):
                    self.assertTrue(sess.handle_line("/consolidate --dry-run"))
                    rc = cli_main(["--consolidate", "--dry-run", "--repo", str(proj)])
            finally:
                sess.shutdown()
            self.assertEqual(rc, 0)
            self.assertEqual(sess.state.msgs[0]["content"], msgs0_before)
            self.assertGreaterEqual(len(seen_payloads), 3)
            self.assertEqual(seen_payloads[2]["response_format"]["type"], "json_object")

    def test_prefilter_prompt_cap_and_generation_timeout_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            proj.mkdir()
            mem_db = root / "memory.db"
            tr_db = root / "traces.db"

            # Seed 60 distinct unique memories + 1 true duplicate pair (same key + high overlap)
            for i in range(60):
                memory_ops.native_remember(
                    f"fact | topic_{i} | Distinct subsystem note alpha_{i} gamma_{i * 7}",
                    db_path=mem_db,
                )
            memory_ops.native_remember("decision | auth | Rotate JWT signing keys every 30 days", db_path=mem_db)
            memory_ops.native_remember("decision | auth | Rotate JWT signing keys on 30 day cadence", db_path=mem_db)
            _seed_trace(tr_db, trace_hash="t_compact", problem="err compact", final_fix="fix compact", repo="proj")

            seen_req: list[tuple[dict, float]] = []

            def _capture_req(req, timeout=0.0):
                seen_req.append((json.loads(req.data.decode("utf-8")), float(timeout)))
                return _RespCtx(
                    json.dumps({"choices": [{"message": {"content": '{"lesson_candidates": [], "memory_merges": []}'}}]}).encode("utf-8")
                )

            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                mock.patch("engine.consolidate.urllib.request.urlopen", side_effect=_capture_req),
            ):
                consolidate.run_consolidation(repo_path=proj, memory_db_path=mem_db, traces_db_path=tr_db, dry_run=True)

            self.assertEqual(len(seen_req), 1)
            payload_body, used_timeout = seen_req[0]
            self.assertEqual(used_timeout, 180.0)
            self.assertLessEqual(payload_body["max_tokens"], 1536)
            user_prompt_str = payload_body["messages"][1]["content"]
            self.assertLessEqual(len(user_prompt_str), consolidate.MAX_CONSOLIDATE_PROMPT_CHARS)
            sent_obj = json.loads(user_prompt_str)
            # Only the 2 matching 'auth' memories should be sent, NOT all 62
            self.assertLessEqual(len(sent_obj["memories"]), 4)
            self.assertTrue(any("JWT signing keys" in m["content"] for m in sent_obj["memories"]))

            # Timeout when server is ready reports clear generation timeout, NOT "unreachable"
            with (
                mock.patch("engine.consolidate.fetch_server_model_info", return_value={"id": "mistral-5-nano"}),
                mock.patch("engine.consolidate.get_health_status", return_value="ready"),
                mock.patch("engine.consolidate.urllib.request.urlopen", side_effect=TimeoutError("timed out")),
            ):
                with self.assertRaises(consolidate.ConsolidationError) as t_ctx:
                    consolidate.run_consolidation(repo_path=proj, memory_db_path=mem_db, traces_db_path=tr_db, dry_run=True)
                self.assertIn("timed out", str(t_ctx.exception))
                self.assertNotIn("unreachable", str(t_ctx.exception))


if __name__ == "__main__":
    unittest.main()
