"""Unit tests for Phase 2 verified-trajectory logger and Windows/3.14 packaging polish."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.state import AgentState, default_plan
from engine import executor
from engine.adapters import make_tool_fn
from engine.trace_log import (
    TRACE_SCHEMA_VERSION,
    TraceRecorder,
    canonical_verify_key,
    is_tracing_enabled,
    normalize_command_key,
    open_traces_db,
    resolve_traces_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TraceLogTests(unittest.TestCase):
    def test_disabled_by_default_creates_no_db(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(is_tracing_enabled())
            self.assertIsNone(TraceRecorder.from_env())

        with mock.patch.dict(os.environ, {"GIN_TRACES": "1"}, clear=False):
            self.assertTrue(is_tracing_enabled())

    def test_strict_pairing_records_fail_fix_pass_and_skips_flaky_reruns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "shared" / "traces.db"
            sid = ["s1"]
            rec = TraceRecorder(db_path=db_path, session_id_fn=lambda: sid[0])

            # 1. Fail -> immediate rerun passes (no fix step) => NOT logged.
            self.assertIsNone(rec.observe("run", "python3 -m unittest", "exit 1: AssertionError", cwd=tmp))
            self.assertIsNone(rec.observe("run", "python3   -m   unittest", "OK", cwd=tmp))

            # 2. Fail -> inspection-only shell/read -> passes => STILL NOT logged (no edit/fix).
            self.assertIsNone(rec.observe("run", "python3 test.py", "exit 1: boom", cwd=tmp))
            self.assertIsNone(rec.observe("read", "mod.py 1 10", "1: pass", cwd=tmp))
            self.assertIsNone(rec.observe("run", "ls -la", "mod.py", cwd=tmp))
            self.assertIsNone(rec.observe("run", "python3 test.py", "all good", cwd=tmp))

            # 3. `error:` / `denied` never opens an episode.
            self.assertIsNone(rec.observe("run", "rm -rf /", "denied", cwd=tmp))
            self.assertIsNone(rec.observe("run", "broken", "error: unclosed quote", cwd=tmp))

            # 4. Fail -> unrelated command -> edit -> same normalized command passes => 1 verified row!
            self.assertIsNone(
                rec.observe(
                    "run",
                    f"python3 -m unittest  app_test.py",
                    f"exit 1: FAILED at {tmp}/app.py using key sk-nano-supersecretkey123456",
                    cwd=tmp,
                )
            )
            self.assertIsNone(rec.observe("run", "pwd", tmp, cwd=tmp))
            self.assertIsNone(rec.observe("edit", f"[edit] {tmp}/app.py\n[find]\na\n[replace]\nb\nEND", f"edited {tmp}/app.py (1 exact match)", cwd=tmp))
            row_id = rec.observe("run", "python3   -m unittest app_test.py", "Ran 3 tests\nOK", cwd=tmp)
            self.assertIsNotNone(row_id)

            # Duplicate exact episode is ignored idempotently (`INSERT OR IGNORE`).
            rec.observe(
                "run",
                "python3 -m unittest app_test.py",
                f"exit 1: FAILED at {tmp}/app.py using key sk-nano-supersecretkey123456",
                cwd=tmp,
            )
            rec.observe("edit", f"[edit] {tmp}/app.py\n[find]\na\n[replace]\nb\nEND", f"edited {tmp}/app.py (1 exact match)", cwd=tmp)
            dup_id = rec.observe("run", "python3 -m unittest app_test.py", "Ran 3 tests\nOK", cwd=tmp)
            self.assertIsNone(dup_id)

            conn = sqlite3.connect(str(db_path))
            rows = conn.execute(
                "SELECT schema_version, session_id, problem, diagnosis, final_fix, tool_outputs_summary, verified, repo_context FROM verified_trajectories"
            ).fetchall()
            conn.close()
            self.assertEqual(len(rows), 1)
            sv, sess, prob, diag, fix, summary, verified, rctx = rows[0]
            self.assertEqual(sv, TRACE_SCHEMA_VERSION)
            self.assertEqual(sess, "s1")
            self.assertEqual(verified, 1)
            self.assertIn("REDACTED_API_KEY", prob)
            self.assertNotIn("sk-nano-supersecretkey", prob)
            self.assertNotIn(str(Path.home()), prob)
            self.assertIn("<repo>", prob)
            self.assertEqual(len(json.loads(diag)), 2)  # pwd + edit
            self.assertIn("edit:", fix)
            self.assertIn("[PASS exit 0]", summary)
            self.assertIn("langs", json.loads(rctx))

            # 5. Session reset clears open episodes cleanly.
            rec.observe("run", "pytest", "exit 1: fail", cwd=tmp)
            rec.observe("write", "[write] f.py\nx=1\nEND", "wrote f.py", cwd=tmp)
            sid[0] = "s2"
            self.assertIsNone(rec.observe("run", "pytest", "passed", cwd=tmp))
            conn = sqlite3.connect(str(db_path))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM verified_trajectories").fetchone()[0], 1)
            conn.close()

    def test_coexists_with_plastic_tables_and_preserves_user_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "traces.db"
            pre = sqlite3.connect(str(db_path))
            pre.executescript(
                """
                PRAGMA user_version = 7;
                CREATE TABLE traces (id INTEGER PRIMARY KEY, note TEXT);
                INSERT INTO traces (note) VALUES ('plastic-entry');
                """
            )
            pre.commit()
            pre.close()

            conn = open_traces_db(db_path)
            conn.close()

            chk = sqlite3.connect(str(db_path))
            tables = {r[0] for r in chk.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            uv = chk.execute("PRAGMA user_version").fetchone()[0]
            jm = chk.execute("PRAGMA journal_mode").fetchone()[0]
            plastic_rows = chk.execute("SELECT note FROM traces").fetchall()
            chk.close()

            self.assertIn("traces", tables)
            self.assertIn("verified_trajectories", tables)
            self.assertEqual(uv, 7)
            self.assertNotEqual(str(jm).lower(), "wal")
            self.assertEqual(plastic_rows, [("plastic-entry",)])

    def test_make_tool_fn_integration_and_doctor_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            db_path = tmp_p / "ep_traces.db"
            check_cmd = f"{sys.executable} -c \"import os, sys; sys.exit(0 if os.path.exists('ok.txt') else 1)\""
            with mock.patch.dict(os.environ, {"GIN_TRACES": "1", "GIN_TRACES_DB": str(db_path)}):
                self.assertEqual(resolve_traces_path(), db_path.resolve())
                st = AgentState(cwd=str(tmp_p), autonomy="unleashed")
                tf = make_tool_fn(session_id_fn=lambda: "sess-int-1")

                r1 = tf(f"[tool] run {check_cmd}", st)
                self.assertIsNotNone(r1)
                self.assertTrue(r1.failed)

                r2 = tf(f"[write] {tmp_p / 'ok.txt'}\nready\nEND", st)
                self.assertIsNotNone(r2)
                self.assertFalse(r2.failed)

                r3 = tf(f"[tool] run {normalize_command_key(check_cmd)}", st)
                self.assertIsNotNone(r3)
                self.assertFalse(r3.failed)

                from scripts.doctor import collect_doctor_checks

                _, items = collect_doctor_checks(check_server=False)
                tr_item = [x for x in items if x[1] == "Traces"]
                self.assertTrue(tr_item)
                self.assertEqual(tr_item[0][0], "ok")
                self.assertIn("1 verified", tr_item[0][2])

            conn = sqlite3.connect(str(db_path))
            rows = conn.execute("SELECT session_id, verified FROM verified_trajectories").fetchall()
            conn.close()
            self.assertEqual(rows, [("sess-int-1", 1)])

    def test_canonical_verify_key_and_live_prom_test_sequence(self) -> None:
        base = "cd /tmp/prom_live_test && python3 -m unittest test_parser.py 2>&1"
        v_only = "cd /tmp/prom_live_test && python3 -m unittest test_parser.py -v 2>&1"
        v_pipe_chain = (
            "cd /tmp/prom_live_test && python3 -m unittest test_parser.py -v 2>&1 | tail -n 15 "
            '&& python3 -c "print(\'smoke\')"'
        )
        v_plain = "cd /tmp/prom_live_test && python3 -m unittest test_parser.py -v"

        k_base = canonical_verify_key(base)
        self.assertEqual(k_base, "python3 -m unittest test_parser.py")
        self.assertEqual(canonical_verify_key(v_only), k_base)
        self.assertEqual(canonical_verify_key(v_pipe_chain), k_base)
        self.assertEqual(canonical_verify_key(v_plain), k_base)
        self.assertNotEqual(canonical_verify_key("python3 -m unittest test_other.py"), k_base)
        self.assertNotEqual(canonical_verify_key("python3 -m unittest test_parser.py -k foo"), k_base)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            db_path = tmp_p / "shared" / "traces.db"
            (tmp_p / "parser.py").write_text("def parse_ports(raw):\n    return []\n", encoding="utf-8")
            (tmp_p / "test_parser.py").write_text(
                "import unittest\nfrom parser import parse_ports\n"
                "class T(unittest.TestCase):\n"
                "    def test_p(self): self.assertEqual(parse_ports('80,82'), [80, 82])\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"GIN_TRACES": "1", "GIN_TRACES_DB": str(db_path)}):
                st = AgentState(cwd=str(tmp_p), autonomy="unleashed")
                tf = make_tool_fn(session_id_fn=lambda: "exec-loop-1")

                # Step 1 fail
                r1 = tf(f"[tool] run cd {tmp_p} && {sys.executable} -m unittest test_parser.py 2>&1", st)
                self.assertIsNotNone(r1)
                self.assertTrue(r1.failed)

                # Step 2 fix via write + edit
                r2 = tf(f"[write] {tmp_p / 'parser.py'}\ndef parse_ports(raw):\n    return [int(x) for x in raw.split(',')]\nEND", st)
                self.assertIsNotNone(r2)
                self.assertFalse(r2.failed)
                r3 = tf(
                    f"[edit] {tmp_p / 'parser.py'}\n[find]\nreturn [int(x) for x in raw.split(',')]\n"
                    "[replace]\nreturn sorted(int(x.strip()) for x in raw.split(',') if x.strip())\nEND",
                    st,
                )
                self.assertIsNotNone(r3)
                self.assertFalse(r3.failed)

                # Step 3 verify with -v, pipe tail, and chained follow-up
                r4 = tf(
                    f"[tool] run cd {tmp_p} && {sys.executable} -m unittest test_parser.py -v 2>&1 | tail -n 15 && {sys.executable} -c \"print('ok')\"",
                    st,
                )
                self.assertIsNotNone(r4)
                self.assertFalse(r4.failed)

            conn = sqlite3.connect(str(db_path))
            rows = conn.execute("SELECT session_id, verified, final_fix FROM verified_trajectories").fetchall()
            conn.close()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], "exec-loop-1")
            self.assertEqual(rows[0][1], 1)
            self.assertIn("write:", rows[0][2])
            self.assertIn("edit:", rows[0][2])

    def test_executor_auto_test_affected_closes_open_trace_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            db_path = tmp_p / "traces.db"
            (tmp_p / "parser.py").write_text("def parse_ports(raw):\n    return []\n", encoding="utf-8")
            (tmp_p / "test_parser.py").write_text(
                "import unittest\nfrom parser import parse_ports\n"
                "class T(unittest.TestCase):\n"
                "    def test_p(self): self.assertEqual(parse_ports('80'), [80])\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"GIN_TRACES": "1", "GIN_TRACES_DB": str(db_path)}):
                st = AgentState(cwd=str(tmp_p), autonomy="unleashed", auto_test=True)
                tf = make_tool_fn(session_id_fn=lambda: "auto-test-sess")
                plan = default_plan(
                    "Fix parser",
                    ["Inspect test_parser.py failure", "Fix parse_ports in parser.py"],
                )
                turns = [
                    (f"[tool] run {sys.executable} -m unittest test_parser.py 2>&1", "stop"),
                    ("Reproduced failure in test_parser.py.", "stop"),
                    (f"[write] {tmp_p / 'parser.py'}\ndef parse_ports(raw):\n    return [int(raw)]\nEND", "stop"),
                    ("Fixed parse_ports.", "stop"),
                ]

                def _chat(_msgs, _dec):
                    return turns.pop(0)

                ex = executor.StepExecutor(
                    chat_fn=_chat,
                    tool_fn=tf,
                    plan_path=tmp_p / "plan.json",
                    state_path=tmp_p / "state.json",
                    auto_test_affected=True,
                )
                r_step1 = ex.run_step(st, plan, plan["steps"][0])
                r_step2 = ex.run_step(st, plan, plan["steps"][1])
                self.assertEqual(r_step1.status, "done")
                self.assertEqual(r_step2.status, "done")

            conn = sqlite3.connect(str(db_path))
            rows = conn.execute("SELECT session_id, verified FROM verified_trajectories").fetchall()
            conn.close()
            self.assertEqual(rows, [("auto-test-sess", 1)])


class PackagingAndWindowsSetupTests(unittest.TestCase):
    def test_pyproject_pep639_spdx_compliance(self) -> None:
        raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        data = tomllib.loads(raw)
        project = data["project"]
        build_reqs = data["build-system"]["requires"]

        self.assertEqual(project["license"], "MIT")
        self.assertIn("LICENSE", project.get("license-files", []))
        self.assertTrue((REPO_ROOT / "LICENSE").is_file())
        classifiers = project.get("classifiers", [])
        self.assertFalse(any(str(c).startswith("License ::") for c in classifiers))
        self.assertTrue(any("setuptools>=77" in r for r in build_reqs))
        self.assertIn("wheel", build_reqs)

    def test_setup_ps1_fail_fast_python314_and_gin_alias_warning(self) -> None:
        ps1 = (REPO_ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8")
        self.assertIn('"-3.14"', ps1)
        self.assertIn("$LASTEXITCODE", ps1)
        self.assertIn('"setuptools>=77" wheel', ps1)
        self.assertIn("Get-Alias gin", ps1)
        self.assertIn("Get-ComputerInfo", ps1)
        self.assertIn("Remove-Item Alias:gin", ps1)
        # Strict fail-fast: must not keep partial rich-only fallback after failed editable install.
        self.assertNotIn('pip install "rich>=13.0"', ps1)


if __name__ == "__main__":
    unittest.main()
