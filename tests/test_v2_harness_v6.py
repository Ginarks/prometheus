"""Tests for v6 harness upgrades: PROMETHEUS.md/AGENTS.md discovery, hooks, web/LSP diagnostics, and xs scout."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.state import AgentState, default_plan
from engine.adapters import make_tool_fn
from engine.context import build_state_card
from engine.executor import StepExecutor
from engine.hooks import load_lifecycle_hooks, load_project_instructions, run_hooks
from engine.lsp_ops import (
    _run_lsp_diagnostics_with_server,
    check_web_crossfile_semantics,
    diagnose_workspace_targets,
    encode_lsp_message,
    parse_lsp_frames,
)
from engine.repl_turns import generate_plan_spec
from engine.router import ModelRouter
from engine.scout import execute_readonly_scout_tools, make_step_scout_fn, run_read_only_scout
from engine.step_diag import run_static_lint_checks


class TestAgentsMdAndHooks(unittest.TestCase):
    def test_project_instructions_discovery_walks_to_git_root_and_injects_state_card(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            (root / "AGENTS.md").write_text("Always run targeted unittest after edits.", encoding="utf-8")
            sub = root / "pkg" / "sub"
            sub.mkdir(parents=True)
            (sub / "PROMETHEUS.md").write_text("Module rule: keep functions pure.", encoding="utf-8")

            loaded = load_project_instructions(sub, max_chars=800)
            self.assertIn("Module rule: keep functions pure.", loaded)
            self.assertIn("Always run targeted unittest after edits.", loaded)

            plan = default_plan("Update helper", ["Update helper module"])
            card = build_state_card(
                plan,
                plan["steps"][0],
                state_path=root / "state.md",
                cwd=str(sub),
                target_tokens=900,
            )
            self.assertIn("Project Instructions:", card)
            self.assertIn("Module rule: keep functions pure.", card)

    def test_generate_plan_spec_includes_project_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "AGENTS.md").write_text("Use strict typing and offline fixtures.", encoding="utf-8")
            seen_prompts: list[str] = []

            class _Sess:
                state = AgentState(cwd=str(root))
                router = ModelRouter()
                route_mode = "auto"

                @staticmethod
                def chat_fn(msgs, _decision):
                    seen_prompts.append(msgs[1]["content"])
                    return "1. Implement fixture\n2. Verify tests", "stop"

            steps, _contract = generate_plan_spec(_Sess(), "Add strict fixture")
            self.assertEqual(len(steps), 2)
            self.assertIn("Use strict typing and offline fixtures.", seen_prompts[0])

    def test_pre_and_post_tool_use_hooks_enforced_in_make_tool_fn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prom = root / ".prometheus"
            prom.mkdir()
            hook_cfg = {
                "PreToolUse": [
                    {
                        "matcher": r"^(run\s+.*rm\s+-rf|write\s+.*\.env)",
                        "command": "echo 'blocked dangerous action' >&2; exit 1",
                    }
                ],
                "PostToolUse": [
                    {
                        "matcher": r"^write\s+",
                        "command": "echo \"post-verified:$GIN_HOOK_VERB\"",
                    }
                ],
            }
            (prom / "hooks.json").write_text(json.dumps(hook_cfg), encoding="utf-8")

            loaded = load_lifecycle_hooks(root, global_hooks_path=None)
            self.assertEqual(len(loaded["PreToolUse"]), 1)

            allowed, block_msg = run_hooks(
                "PreToolUse",
                verb="run",
                action="rm -rf /tmp/foo",
                cwd=str(root),
                global_hooks_path=None,
            )
            self.assertFalse(allowed)
            self.assertIn("blocked dangerous action", block_msg)

            with patch("engine.hooks.DEFAULT_HOOKS_PATH", root / "missing_global_hooks.json"):
                tool_fn = make_tool_fn()
                st = AgentState(cwd=str(root))

                res_blocked_run = tool_fn("[tool] run rm -rf nope", st)
                self.assertIsNotNone(res_blocked_run)
                assert res_blocked_run is not None
                self.assertTrue(res_blocked_run.failed)
                self.assertIn("blocked dangerous action", res_blocked_run.output)

                res_blocked_write = tool_fn("[write] .env\nSECRET=1\nEND", st)
                self.assertIsNotNone(res_blocked_write)
                assert res_blocked_write is not None
                self.assertTrue(res_blocked_write.failed)
                self.assertFalse((root / ".env").exists())

                res_ok_write = tool_fn("[write] hello.txt\nworld\nEND", st)
                self.assertIsNotNone(res_ok_write)
                assert res_ok_write is not None
                self.assertFalse(res_ok_write.failed)
                self.assertIn("post-verified:write", res_ok_write.output)


class TestLspAndWebSemantics(unittest.TestCase):
    def test_web_crossfile_semantics_catches_dom_id_and_export_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "js").mkdir()
            (root / "index.html").write_text(
                '<!doctype html><html><body><div id="stage"></div>'
                '<script type="module" src="js/main.js"></script></body></html>',
                encoding="utf-8",
            )
            (root / "js" / "game.js").write_text(
                "export function startGame(el) { return el; }\n",
                encoding="utf-8",
            )
            (root / "js" / "main.js").write_text(
                "import { boot } from './game.js';\n"
                "import './missing.js';\n"
                "const el = document.getElementById('app');\n"
                "boot(el);\n",
                encoding="utf-8",
            )

            issues = check_web_crossfile_semantics([root / "index.html", root / "js" / "main.js"], cwd=str(root))
            joined = "\n".join(issues)
            self.assertIn("#app", joined)
            self.assertIn("boot", joined)
            self.assertIn("./missing.js", joined)

            ok_lint, lint_msg = run_static_lint_checks([root / "js" / "main.js"], cwd=str(root))
            self.assertFalse(ok_lint)
            self.assertIn("static check failed (semantic/LSP)", lint_msg)

            # Fix the DOM ID, import name, and missing file -> clean!
            (root / "js" / "missing.js").write_text("export const ready = true;\n", encoding="utf-8")
            (root / "js" / "main.js").write_text(
                "import { startGame } from './game.js';\n"
                "import { ready } from './missing.js';\n"
                "const el = document.getElementById('stage');\n"
                "const dyn = document.createElement('div'); dyn.id = 'hud';\n"
                "const q = document.querySelector('#hud');\n"
                "if (ready) startGame(el || q);\n",
                encoding="utf-8",
            )
            clean_issues = check_web_crossfile_semantics([root / "js" / "main.js"], cwd=str(root))
            self.assertEqual(clean_issues, [])
            ok_diag, diag_txt = diagnose_workspace_targets([root], cwd=str(root), use_lsp=False)
            self.assertTrue(ok_diag)
            self.assertEqual(diag_txt, "")

            tool_fn = make_tool_fn()
            diag_res = tool_fn("[tool] diag .", AgentState(cwd=str(root)))
            self.assertIsNotNone(diag_res)
            assert diag_res is not None
            self.assertFalse(diag_res.failed)
            self.assertIn("diag: clean", diag_res.output)

    def test_lsp_stdio_framing_and_publish_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py_file = root / "app.py"
            py_file.write_text("x = unknown_var\n", encoding="utf-8")

            notif = encode_lsp_message(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {
                        "uri": py_file.as_uri(),
                        "diagnostics": [
                            {
                                "range": {"start": {"line": 0, "character": 4}},
                                "severity": 1,
                                "message": '"unknown_var" is not defined',
                            }
                        ],
                    },
                }
            )
            decoded = parse_lsp_frames(notif)
            self.assertEqual(len(decoded), 1)
            self.assertEqual(decoded[0]["method"], "textDocument/publishDiagnostics")

            class _FakeStdin:
                def write(self, _data):
                    return len(_data)

                def close(self):
                    pass

            class _FakeProc:
                stdin = _FakeStdin()
                stdout = object()

                def communicate(self, timeout=4.0):
                    return notif, b""

                def kill(self):
                    pass

            with patch("engine.lsp_ops.subprocess.Popen", return_value=_FakeProc()):
                diags = _run_lsp_diagnostics_with_server([py_file], root, ["fake-lsp"])
            self.assertEqual(len(diags), 1)
            self.assertIn("app.py:1 [error]", diags[0])
            self.assertIn("unknown_var", diags[0])


class TestXsScout(unittest.TestCase):
    def test_execute_readonly_scout_tools_blocks_writes_and_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.py").write_text("def target_fn():\n    return 42\n", encoding="utf-8")

            out, had = execute_readonly_scout_tools(
                "[tool] grep target_fn .\n[write] evil.py\nx=1\nEND\n[tool] run rm -rf /",
                cwd=str(root),
            )
            self.assertTrue(had)
            self.assertIn("target_fn", out)
            self.assertIn("blocked", out)
            self.assertFalse((root / "evil.py").exists())

    def test_run_read_only_scout_llm_and_deterministic_and_executor_injection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for idx in range(4):
                (root / f"mod{idx}.py").write_text(f"def fn_{idx}():\n    return {idx}\n", encoding="utf-8")

            # 1) Deterministic fallback via [tool] scout
            tool_fn = make_tool_fn()
            st = AgentState(cwd=str(root))
            scout_res = tool_fn("[tool] scout locate fn_2", st)
            self.assertIsNotNone(scout_res)
            assert scout_res is not None
            self.assertFalse(scout_res.failed)
            self.assertIn("mod2.py", scout_res.output)

            # 2) Multi-turn xs LLM scout
            tiers_used: list[str] = []
            scout_replies = iter(
                [
                    ("[tool] grep fn_2 .", "stop"),
                    ("Scout Brief: `mod2.py:1-2` defines `fn_2()`.", "stop"),
                ]
            )

            def _scout_chat(_msgs, decision):
                tiers_used.append(decision.tier)
                return next(scout_replies)

            brief = run_read_only_scout(
                "Update fn_2",
                cwd=str(root),
                state=st,
                chat_fn=_scout_chat,
                router=ModelRouter(),
            )
            self.assertEqual(tiers_used, ["xs", "xs"])
            self.assertIn("mod2.py:1-2", brief)

            # 3) StepExecutor scout_fn injects brief cleanly into turn-1 State Card
            seen_cards: list[str] = []
            exec_replies = iter(
                [
                    ("[tool] read_sym mod2.py fn_2", "stop"),
                    ("Verified mod2.py fn_2 implementation.", "stop"),
                ]
            )

            def _exec_chat(msgs, _decision):
                seen_cards.append(msgs[1]["content"])
                return next(exec_replies)

            step_scout = make_step_scout_fn(
                chat_fn=lambda _m, _d: ("Files: `mod2.py:1-2` (`fn_2`).", "stop"),
                router=ModelRouter(),
            )
            plan = default_plan("Check fn_2", ["Inspect mod2 and summarize fn_2"])
            executor = StepExecutor(
                chat_fn=_exec_chat,
                tool_fn=tool_fn,
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                scout_fn=step_scout,
            )
            res = executor.run_step(st, plan, plan["steps"][0])
            self.assertEqual(res.status, "done")
            self.assertIn("[xs scout brief]", seen_cards[0])
            self.assertIn("mod2.py:1-2", seen_cards[0])


if __name__ == "__main__":
    unittest.main()
