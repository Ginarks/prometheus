#!/usr/bin/env python3
"""Live local-LLM coding agent benchmark suite ("David vs Goliath" eval harness)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.request

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.state import AgentState, default_plan, save_plan
from engine import adapters
from engine.adapters import make_chat_fn, make_tool_fn
from engine.executor import StepExecutor
from engine.repl_turns import generate_plan_spec, replan_from_blocker
from engine.router import ModelRouter
from engine.server import LlamaServerManager


@dataclass
class TaskResult:
    name: str
    passed: bool
    wall_s: float
    plan_status: str
    steps_done: int
    steps_total: int
    tool_calls: int
    tool_errors: int
    edit_misses: int
    grader_note: str


@dataclass(frozen=True)
class BenchTask:
    name: str
    goal: str
    setup_fn: Callable[[Path], list[str]]
    grade_fn: Callable[[Path], tuple[bool, str]]
    use_planner: bool = False


def _run_py_check(root: Path, code: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode == 0:
        return True, "ok"
    err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
    return False, err[-400:]


# --- Task 1: Multi-file brownfield bugfix & feature extension ---
def _setup_bugfix_refactor(root: Path) -> list[str]:
    (root / "inventory").mkdir()
    (root / "tests").mkdir()
    (root / "inventory" / "__init__.py").write_text("", encoding="utf-8")
    (root / "inventory" / "pricing.py").write_text(
        "def line_total(unit_price: float, qty: int) -> float:\n"
        "    # BUG: does not apply 10% bulk discount when qty >= 10\n"
        "    return round(unit_price * qty, 2)\n",
        encoding="utf-8",
    )
    (root / "inventory" / "orders.py").write_text(
        "from inventory.pricing import line_total\n\n"
        "def order_total(items: list[tuple[float, int]], coupon_pct: float = 0.0, tax_pct: float = 0.0) -> float:\n"
        "    sub = sum(line_total(p, q) for p, q in items)\n"
        "    # BUG: tax applied before coupon instead of after coupon, and coupon_pct not clamped\n"
        "    taxed = sub * (1.0 + tax_pct / 100.0)\n"
        "    return round(taxed - sub * (coupon_pct / 100.0), 2)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_orders.py").write_text(
        "import unittest\n"
        "from inventory.pricing import line_total\n"
        "from inventory.orders import order_total\n\n"
        "class TestOrders(unittest.TestCase):\n"
        "    def test_bulk_discount(self):\n"
        "        self.assertEqual(line_total(10.0, 10), 90.0)\n"
        "        self.assertEqual(line_total(10.0, 9), 90.0)\n\n"
        "    def test_coupon_then_tax(self):\n"
        "        # 100 -> 20% off = 80 -> +10% tax = 88.0\n"
        "        self.assertEqual(order_total([(10.0, 5), (25.0, 2)], coupon_pct=20.0, tax_pct=10.0), 88.0)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )
    return [
        "Run python3 -m unittest discover -s tests to observe current failures",
        "Fix line_total in inventory/pricing.py (10% discount when qty >= 10) and order_total in inventory/orders.py (apply coupon before tax)",
        "Re-run python3 -m unittest discover -s tests and verify zero failures",
    ]


def _grade_bugfix_refactor(root: Path) -> tuple[bool, str]:
    return _run_py_check(
        root,
        "import unittest\n"
        "from inventory.pricing import line_total\n"
        "from inventory.orders import order_total\n"
        "assert line_total(10.0, 10) == 90.0, f'got {line_total(10.0, 10)}'\n"
        "assert line_total(10.0, 5) == 50.0\n"
        "assert order_total([(10.0, 5), (25.0, 2)], coupon_pct=20.0, tax_pct=10.0) == 88.0\n"
        "assert order_total([(10.0, 10)], coupon_pct=50.0, tax_pct=20.0) == 54.0\n"
        "suite = unittest.defaultTestLoader.discover('tests')\n"
        "res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
        "assert res.wasSuccessful(), 'tests failed'\n",
    )


# --- Task 2: Thread-safe Rate Limiter module from spec ---
def _setup_new_module(root: Path) -> list[str]:
    (root / "rate_limiter").mkdir()
    (root / "tests").mkdir()
    (root / "rate_limiter" / "__init__.py").write_text("", encoding="utf-8")
    return [
        "Create rate_limiter/limiter.py implementing thread-safe TokenBucketLimiter(rate, capacity, clock=time.monotonic) with allow(tokens=1)->bool, and SlidingWindowLimiter(max_calls, window_s, clock=time.monotonic) with allow()->bool",
        "Create tests/test_limiter.py verifying refill over fake clock, burst capacity cap, sliding window expiry, and threading safety, then run python3 -m unittest discover -s tests",
    ]


def _grade_new_module(root: Path) -> tuple[bool, str]:
    return _run_py_check(
        root,
        "import unittest\n"
        "from rate_limiter.limiter import TokenBucketLimiter, SlidingWindowLimiter\n"
        "t = [100.0]\n"
        "tb = TokenBucketLimiter(rate=2.0, capacity=4, clock=lambda: t[0])\n"
        "assert [tb.allow() for _ in range(5)] == [True, True, True, True, False]\n"
        "t[0] += 1.0\n"
        "assert tb.allow() and tb.allow() and not tb.allow()\n"
        "t2 = [0.0]\n"
        "sw = SlidingWindowLimiter(max_calls=2, window_s=5.0, clock=lambda: t2[0])\n"
        "assert sw.allow() and sw.allow() and not sw.allow()\n"
        "t2[0] += 5.1\n"
        "assert sw.allow()\n"
        "res = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.discover('tests'))\n"
        "assert res.wasSuccessful()\n",
    )


# --- Task 3: Brownfield KVStore Compare-And-Swap + Prefix Query ---
def _setup_kv_feature(root: Path) -> list[str]:
    (root / "kvstore").mkdir()
    (root / "tests").mkdir()
    (root / "kvstore" / "__init__.py").write_text("", encoding="utf-8")
    (root / "kvstore" / "store.py").write_text(
        "import json\nimport time\nfrom pathlib import Path\n\n"
        "class KVStore:\n"
        "    def __init__(self, path: str | Path, clock=time.monotonic):\n"
        "        self.path = Path(path)\n"
        "        self._clock = clock\n"
        "        self._data: dict[str, tuple[object, float | None]] = {}\n\n"
        "    def set(self, key: str, value: object, ttl_s: float | None = None) -> None:\n"
        "        exp = (self._clock() + ttl_s) if ttl_s is not None else None\n"
        "        self._data[key] = (value, exp)\n\n"
        "    def get(self, key: str, default=None):\n"
        "        item = self._data.get(key)\n"
        "        if item is None:\n"
        "            return default\n"
        "        val, exp = item\n"
        "        if exp is not None and self._clock() >= exp:\n"
        "            del self._data[key]\n"
        "            return default\n"
        "        return val\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_store.py").write_text(
        "import tempfile, unittest\n"
        "from pathlib import Path\n"
        "from kvstore.store import KVStore\n\n"
        "class TestKVStore(unittest.TestCase):\n"
        "    def test_ttl(self):\n"
        "        now = [10.0]\n"
        "        with tempfile.TemporaryDirectory() as d:\n"
        "            s = KVStore(Path(d) / 'db.json', clock=lambda: now[0])\n"
        "            s.set('k', 42, ttl_s=2.0)\n"
        "            self.assertEqual(s.get('k'), 42)\n"
        "            now[0] += 3.0\n"
        "            self.assertIsNone(s.get('k'))\n",
        encoding="utf-8",
    )
    return [
        "Inspect kvstore/store.py and add compare_and_swap(key, expected, new_val, ttl_s=None)->bool (handling expired keys as absent/None) and keys_matching(prefix)->list[str] sorted excluding expired keys",
        "Add unit tests for compare_and_swap and keys_matching in tests/test_store.py and run python3 -m unittest discover -s tests",
    ]


def _grade_kv_feature(root: Path) -> tuple[bool, str]:
    return _run_py_check(
        root,
        "import tempfile, unittest\n"
        "from pathlib import Path\n"
        "from kvstore.store import KVStore\n"
        "now = [0.0]\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    s = KVStore(Path(d) / 'db.json', clock=lambda: now[0])\n"
        "    assert s.compare_and_swap('a', None, 1) is True\n"
        "    assert s.compare_and_swap('a', 999, 2) is False\n"
        "    assert s.compare_and_swap('a', 1, 2, ttl_s=1.0) is True\n"
        "    assert s.get('a') == 2\n"
        "    s.set('user:2', 'b'); s.set('user:1', 'a'); s.set('tmp:1', 'c', ttl_s=0.5)\n"
        "    assert s.keys_matching('user:') == ['user:1', 'user:2']\n"
        "    now[0] += 2.0\n"
        "    assert s.keys_matching('') == ['user:1', 'user:2']\n"
        "    assert s.compare_and_swap('a', None, 7) is True\n"
        "res = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.discover('tests'))\n"
        "assert res.wasSuccessful()\n",
    )


# --- Task 4: Non-trivial INI Config Parser Debug ---
def _setup_debug_ini(root: Path) -> list[str]:
    (root / "parser").mkdir()
    (root / "tests").mkdir()
    (root / "parser" / "__init__.py").write_text("", encoding="utf-8")
    (root / "parser" / "ini_cfg.py").write_text(
        "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
        "    res: dict[str, dict[str, str]] = {}\n"
        "    cur = ''\n"
        "    for raw in text.splitlines():\n"
        "        line = raw.split('#', 1)[0].strip()\n"
        "        if not line:\n"
        "            continue\n"
        "        if line.startswith('[') and line.endswith(']'):\n"
        "            cur = line[1:-1].strip()\n"
        "            res.setdefault(cur, {})\n"
        "        elif '=' in line and cur:\n"
        "            k, v = line.split('=', 1)\n"
        "            res[cur][k.strip()] = v.strip()\n"
        "    return res\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_ini_cfg.py").write_text(
        "import unittest\n"
        "from parser.ini_cfg import parse_ini\n\n"
        "CFG = '''\n"
        "[base]\n"
        "url = \"http://x/#anchor\" # inline comment\n"
        "mode = prod\n\n"
        "[child:base]\n"
        "mode = dev\n"
        "'''\n\n"
        "class TestIni(unittest.TestCase):\n"
        "    def test_quotes_and_inheritance(self):\n"
        "        d = parse_ini(CFG)\n"
        "        self.assertEqual(d['base']['url'], 'http://x/#anchor')\n"
        "        self.assertEqual(d['child']['url'], 'http://x/#anchor')\n"
        "        self.assertEqual(d['child']['mode'], 'dev')\n",
        encoding="utf-8",
    )
    return [
        "Run python3 -m unittest discover -s tests to inspect the parser bugs",
        "Fix parser/ini_cfg.py to preserve '#' inside double/single-quoted values (stripping unquoted inline '#' comments and surrounding quotes) and support [child:parent] section inheritance",
        "Re-run python3 -m unittest discover -s tests to confirm all pass",
    ]


def _grade_debug_ini(root: Path) -> tuple[bool, str]:
    return _run_py_check(
        root,
        "import unittest\n"
        "from parser.ini_cfg import parse_ini\n"
        "cfg = '[base]\\ncolor = \"#ff00aa\" # hex\\nport = 8080\\n[api:base]\\nport = 9090\\n'\n"
        "d = parse_ini(cfg)\n"
        "assert d['base']['color'] == '#ff00aa', d\n"
        "assert d['api']['color'] == '#ff00aa', d\n"
        "assert d['api']['port'] == '9090', d\n"
        "res = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.discover('tests'))\n"
        "assert res.wasSuccessful()\n",
    )


# --- Task 5: Full Autonomous /plan -> /exec loop ---
def _setup_plan_and_build(root: Path) -> list[str]:
    return []


def _grade_plan_and_build(root: Path) -> tuple[bool, str]:
    return _run_py_check(
        root,
        "import mdgen\n"
        "html = mdgen.render_markdown('# Title\\n\\nHello **bold** world\\n')\n"
        "assert '<h1>Title</h1>' in html, html\n"
        "assert '<strong>bold</strong>' in html or '<b>bold</b>' in html, html\n",
    )


BENCH_TASKS: tuple[BenchTask, ...] = (
    BenchTask("bugfix_refactor", "Fix multi-file pricing & order total bugs and pass all tests", _setup_bugfix_refactor, _grade_bugfix_refactor),
    BenchTask("new_module_from_spec", "Implement thread-safe TokenBucketLimiter and SlidingWindowLimiter with tests", _setup_new_module, _grade_new_module),
    BenchTask("kv_feature_ext", "Extend KVStore with compare_and_swap and keys_matching and test both", _setup_kv_feature, _grade_kv_feature),
    BenchTask("debug_ini_cfg", "Fix quoted '#' comments and [child:parent] inheritance in parser/ini_cfg.py", _setup_debug_ini, _grade_debug_ini),
    BenchTask(
        "plan_and_build_mdgen",
        "Build mdgen.py with render_markdown(text) supporting # headings, **bold**, *italic*, `code`, and tests/test_mdgen.py that passes",
        _setup_plan_and_build,
        _grade_plan_and_build,
        use_planner=True,
    ),
)


def _detect_live_model(base_url: str) -> str:
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/v1/models", headers={"User-Agent": "gintools/2.0"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict):
            return str(models[0].get("id") or "").strip()
    except Exception:
        pass
    return ""


def run_benchmark(tasks: list[BenchTask], *, verbose: bool = False) -> list[TaskResult]:
    adapters.load_dotenv()
    mgr = LlamaServerManager()
    if not mgr.check_health(timeout=2.0):
        raise RuntimeError(f"llama-server not reachable at {mgr.base_url}")
    live_model = _detect_live_model(mgr.base_url)
    # Keep already-running server pinned without restarting across tiers during evals.
    mgr.ensure_tier = lambda st, _tier: (live_model or st.active_server_model)  # type: ignore[method-assign]
    print(f"[bench] server={mgr.base_url} model={live_model or 'default'}", flush=True)

    results: list[TaskResult] = []
    for task in tasks:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"gin_bench_{task.name}_") as tmp, tempfile.TemporaryDirectory(prefix="gin_bench_meta_") as meta_tmp:
            root = Path(tmp)
            meta_dir = Path(meta_tmp)
            steps = task.setup_fn(root)
            st = AgentState(cwd=str(root), autonomy="unleashed", active_server_model=live_model, auto_test=True)
            router = ModelRouter()

            counters = {"calls": 0, "errors": 0, "edit_misses": 0}

            def _on_tool(out: str, failed: bool) -> None:
                counters["calls"] += 1
                if failed:
                    counters["errors"] += 1
                if "[find] not found" in (out or ""):
                    counters["edit_misses"] += 1

            _chat_fn = make_chat_fn(
                st,
                mgr,
                show_thoughts=False,
                use_heartbeat=False,
                suppress_stream=True,
                timeout=120.0,
            )

            tool_fn = make_tool_fn(allow_path=meta_dir / "allow.txt", confirm_fn=lambda _p: "y", log_fn=lambda _m: None)
            plan_path = meta_dir / "plan.json"
            state_path = meta_dir / "state.md"

            class _PlanSess:
                def __init__(self) -> None:
                    self.state = st
                    self.chat_fn = _chat_fn
                    self.router = router
                    self.route_mode = "auto"

                def _println(self, _msg: str = "") -> None:
                    pass

            psess = _PlanSess()

            if task.use_planner:
                spec_steps, _ = generate_plan_spec(psess, task.goal)
                steps = spec_steps or [task.goal]

            plan = default_plan(task.goal, steps)
            save_plan(plan, plan_path)

            ex = StepExecutor(
                chat_fn=_chat_fn,
                tool_fn=tool_fn,
                router=router,
                server_manager=None,
                auto_test_affected=True,
                enable_static_lint=True,
                enable_diff_critic=True,
                plan_path=plan_path,
                state_path=state_path,
                on_tool=_on_tool,
                replan_fn=lambda p, step, s: replan_from_blocker(psess, p, step, s),
                decompose_fn=lambda p, step, s: replan_from_blocker(psess, p, step, s),
            )
            run_res = ex.run_until_done(st, plan, backoff_seconds=0.0)
            passed, note = task.grade_fn(root)
            wall_s = time.monotonic() - t0
            tr = TaskResult(
                name=task.name,
                passed=passed,
                wall_s=round(wall_s, 1),
                plan_status=run_res.plan_status,
                steps_done=run_res.completed_steps,
                steps_total=run_res.total_steps,
                tool_calls=counters["calls"],
                tool_errors=counters["errors"],
                edit_misses=counters["edit_misses"],
                grader_note=note if not passed else "ok",
            )
            results.append(tr)
            tag = "PASS" if tr.passed else "FAIL"
            print(
                f"  [{tag}] {tr.name:<22} {tr.wall_s:>5.1f}s | steps={tr.steps_done}/{tr.steps_total} ({tr.plan_status}) "
                f"| tools={tr.tool_calls} err={tr.tool_errors} edit_miss={tr.edit_misses}",
                flush=True,
            )
            if verbose and not tr.passed:
                print(f"         note={tr.grader_note}", flush=True)
                for sr in run_res.step_results:
                    if sr.status != "done":
                        print(f"         step #{sr.step_id} {sr.status}: {sr.last_error}", flush=True)
    return results


def verify_fixtures_dry_run(tasks: list[BenchTask]) -> int:
    """Validate that every benchmark fixture sets up cleanly and initially fails its grader."""
    failures = 0
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"gin-dry-{task.name}-") as td:
            root = Path(td)
            steps = task.setup_fn(root)
            passed_initially, note = task.grade_fn(root)
            if (not steps and not task.use_planner) or passed_initially:
                failures += 1
                print(f"  [BAD FIXTURE] {task.name}: steps={len(steps)} passed_initially={passed_initially} ({note})")
            else:
                mode_lbl = "planner" if task.use_planner else f"steps={len(steps)}"
                print(f"  [OK] {task.name:<22} {mode_lbl} initial_grade=fail")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live local coding benchmark suite for gintools/prometheus.")
    ap.add_argument("--tasks", default="", help="Comma-separated task names to run (default: all)")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report")
    ap.add_argument("--list", action="store_true", help="List available benchmark tasks and exit")
    ap.add_argument("--dry-run", action="store_true", help="Validate benchmark fixtures offline without running an LLM")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for t in BENCH_TASKS:
            print(f"{t.name}: {t.goal}")
        return 0

    want = {t.strip() for t in args.tasks.split(",") if t.strip()}
    selected = [t for t in BENCH_TASKS if not want or t.name in want]
    if not selected:
        print(f"No matching tasks in {sorted(want)}. Available: {[t.name for t in BENCH_TASKS]}")
        return 2

    if args.dry_run:
        return verify_fixtures_dry_run(selected)

    res = run_benchmark(selected, verbose=args.verbose)
    passed_n = sum(1 for r in res if r.passed)
    tot_s = round(sum(r.wall_s for r in res), 1)
    tot_err = sum(r.tool_errors for r in res)
    tot_em = sum(r.edit_misses for r in res)
    print(f"\n[summary] {passed_n}/{len(res)} passed in {tot_s}s | tool_errors={tot_err} | edit_misses={tot_em}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([asdict(r) for r in res], indent=2), encoding="utf-8")
    return 0 if passed_n == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
