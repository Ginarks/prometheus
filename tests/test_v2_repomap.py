"""Tests for the PageRank-ranked repo map (engine.context.build_repo_map) and scout wiring."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from engine import context, scout


def _write(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


class RepoMapTempDir(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(self._teardown)

    def _teardown(self) -> None:
        os.chdir(self._cwd)
        self._tmp.cleanup()


class TestBuildRepoMapBasics(RepoMapTempDir):
    def test_empty_and_invalid_inputs_return_empty_string(self):
        self.assertEqual(context.build_repo_map(""), "")
        self.assertEqual(context.build_repo_map(str(self.root / "missing")), "")
        _write(self.root, "a.py", "x = 1\n")
        self.assertEqual(context.build_repo_map(str(self.root), max_tokens=5), "")

    def test_empty_workspace_returns_empty(self):
        self.assertEqual(context.build_repo_map(str(self.root)), "")

    def test_lists_python_files_without_tests_noise(self):
        _write(self.root, "pkg/core.py", "import os\n\n\ndef helper():\n    return os.sep\n")
        _write(self.root, "tests/test_core.py", "from pkg.core import helper\n")

        out = context.build_repo_map(str(self.root), max_tokens=400)
        self.assertIn("pkg/core.py", out)
        self.assertTrue(out.splitlines())

    def test_accepts_pathlib_and_relative_paths(self):
        _write(self.root, "mod.py", "y = 2\n")
        self.assertIn("mod.py", context.build_repo_map(self.root, max_tokens=400))
        self.assertIn("mod.py", context.build_repo_map(".", max_tokens=400))


class TestImportGraphRanking(RepoMapTempDir):
    def test_imported_module_outranks_leaf_consumer(self):
        _write(self.root, "pkg/base.py", "def base():\n    return 1\n")
        for i in range(5):
            _write(self.root, f"pkg/consumer_{i}.py", "from pkg.base import base\n")
        _write(self.root, "pkg/solo.py", "z = 3\n")

        out = context.build_repo_map(str(self.root), max_tokens=2000)
        lines = out.splitlines()
        self.assertGreaterEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("- pkg/base.py"))
        self.assertIn("base()", lines[0])

    def test_git_changed_file_gets_ranking_bonus(self):
        _write(self.root, "alpha.py", "a = 1\n")
        _write(self.root, "zeta.py", "b = 2\n")

        os.system("git init -q . && git add -A && git -c user.email=e@x -c user.name=n commit -qm init")
        _write(self.root, "zeta.py", "b = 3\n")

        out = context.build_repo_map(str(self.root), max_tokens=500)
        self.assertTrue(out.splitlines()[0].startswith("- zeta.py"))

    def test_query_terms_promote_matching_paths(self):
        _write(self.root, "engine/context.py", "def build_repo_map():\n    return ''\n")
        _write(self.root, "engine/other.py", "x = 1\n")

        out = context.build_repo_map(str(self.root), max_tokens=500, query_text="repo map context")
        self.assertTrue(out.splitlines()[0].startswith("- engine/context.py"))
        self.assertIn("build_repo_map()", out.splitlines()[0])

    def test_token_budget_truncates_output(self):
        for i in range(30):
            _write(self.root, f"pkg/mod_{i:02d}.py", f"v{i} = {i}\n")

        out = context.build_repo_map(str(self.root), max_tokens=40)
        self.assertLessEqual(len(out), 200)
        self.assertGreater(len(out.splitlines()), 0)


class TestScoutRepoMapWiring(unittest.TestCase):
    def test_scout_imports_build_repo_map(self):
        self.assertTrue(hasattr(scout, "build_repo_map"))

    def test_scout_system_prompt_mentions_repo_map(self):
        prompt = scout.SCOUT_SYSTEM_PROMPT.lower()
        self.assertIn("repo map", prompt)


if __name__ == "__main__":
    unittest.main()
