"""Tests for scripts/harness_miner.py (GitHub harness commit miner & local comparison) and async_term wrapping."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import harness_miner
from ui.async_term import _wrap_ansi_line, AsyncTerminal


class _FakeResp:
    def __init__(self, body, headers=None):
        self._raw = json.dumps(body).encode("utf-8")
        self.headers = headers or {"X-RateLimit-Remaining": "55"}

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class HarnessMinerAndWrapTests(unittest.TestCase):
    def test_classify_commit_and_harness_filter(self):
        b1 = harness_miner.classify_commit_text("feat: preserve kv-cache prefix and add compaction summary")
        self.assertIn("context_kv_cache", b1)
        self.assertIn("memory_compaction", b1)

        b2 = harness_miner.classify_commit_text("teach: add knowledge graph probe and repair drill")
        self.assertIn("teaching_learning", b2)

        self.assertTrue(harness_miner.is_harness_related("fix(tool): retry on malformed JSON tool_call"))
        self.assertFalse(harness_miner.is_harness_related("chore: bump logo png margin"))

    def test_fetch_dedup_discover_and_comparison_report(self):
        fake_commits = [
            {
                "sha": "aaa111222333444",
                "html_url": "https://github.com/org/repo/commit/aaa111222333444",
                "commit": {
                    "message": "feat: add MCP tool hook and sandbox approval policy\n\nBlocks unsafe shell calls.",
                    "author": {"name": "Alice", "date": "2026-12-01T10:00:00Z"},
                },
            },
            {
                "sha": "bbb111222333444",
                "html_url": "https://github.com/org/repo/commit/bbb111222333444",
                "commit": {
                    "message": "chore: update README badge color",
                    "author": {"name": "Bob", "date": "2026-12-02T10:00:00Z"},
                },
            },
            {
                "sha": "ccc111222333444",
                "html_url": "https://github.com/org/repo/commit/ccc111222333444",
                "commit": {
                    "message": "feat(eval): add SWE-bench trace trajectory runner",
                    "author": {"name": "Alice", "date": "2026-12-03T10:00:00Z"},
                },
            },
        ]

        def _fake_opener(req, timeout=20.0):
            if "/search/repositories" in req.full_url:
                return _FakeResp({"items": [{"full_name": "org/repo"}, {"full_name": "org/other"}]})
            return _FakeResp(fake_commits)

        discovered = harness_miner.discover_harness_repos("agent harness", max_repos=5, opener=_fake_opener)
        self.assertEqual(discovered, ["org/repo", "org/other"])

        recs, meta = harness_miner.fetch_repo_commits(
            "org/repo",
            max_pages=2,
            per_page=10,
            harness_only=True,
            sleep_sec=0.0,
            opener=_fake_opener,
        )
        self.assertEqual(meta["raw_commits"], 3)
        self.assertEqual(meta["matched_commits"], 2)
        self.assertEqual(meta["rate_remaining"], 55)

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "commits.jsonl"
            added1, total1 = harness_miner.save_jsonl_records_dedup(jsonl, recs)
            self.assertEqual((added1, total1), (2, 2))
            # Re-saving same commits deduplicates cleanly
            added2, total2 = harness_miner.save_jsonl_records_dedup(jsonl, recs)
            self.assertEqual((added2, total2), (0, 2))

            local_recs = harness_miner.scan_local_git_commits(Path("."), max_count=50)
            self.assertGreaterEqual(len(local_recs), 5)

            summary = harness_miner.build_comparison_summary(harness_miner.load_jsonl_records(jsonl), local_recs)
            md = harness_miner.render_markdown_report(summary)
            self.assertIn("# Harness Commit Benchmark Report", md)
            self.assertIn("`org/repo`", md)
            self.assertIn("Capability Bucket Comparison", md)
            self.assertIn("eval_benchmark", md)

    def test_wrap_ansi_line_preserves_full_text_and_colors(self):
        long_plain = "The quick brown fox jumps over the lazy dog and keeps going past column eighty with zero clipping!"
        chunks = _wrap_ansi_line(long_plain, 32)
        self.assertGreaterEqual(len(chunks), 3)
        rebuilt = " ".join(p for p, _c in chunks)
        self.assertIn("clipping!", rebuilt)
        for p_part, _c_part in chunks:
            self.assertLessEqual(len(p_part), 32)

        # Styled ANSI line preserves color code on continuation chunks and closes cleanly
        styled = "\x1b[32m" + ("word " * 18).strip() + "\x1b[0m"
        s_chunks = _wrap_ansi_line(styled, 28)
        self.assertGreaterEqual(len(s_chunks), 3)
        self.assertTrue(all("\x1b[32m" in c and c.endswith("\x1b[0m") for _p, c in s_chunks))

        # Kitty image placeholder line passes through untouched
        kitty_line = "\x1b[38;2;0;0;1m\U0010EEEE\U0010EEEE\x1b[0m"
        k_chunks = _wrap_ansi_line(kitty_line, 12)
        self.assertEqual(len(k_chunks), 1)
        self.assertEqual(k_chunks[0][1], kitty_line)

    def test_async_term_viewer_soft_wraps_long_lines_without_truncating(self):
        term = AsyncTerminal()
        term._cols = 40
        term._rows = 16
        term._feed_top = 1
        term._feed_bottom = 12
        term._active = True
        term._dock_active = True
        long_line = "BEGIN_MARKER " + ("detail " * 12) + "END_MARKER_VISIBLE"
        out_buf = io.StringIO()
        term.out_stream = out_buf
        term.open_file_viewer("notes.txt", [long_line])
        rendered = out_buf.getvalue()
        self.assertIn("BEGIN_MARKER", rendered)
        self.assertIn("END_MARKER_VISIBLE", rendered)
        self.assertIn("↪ ", rendered)

    def test_harness_ranker_scoring_voting_and_philosopher_stone_distill(self):
        from scripts import harness_ranker

        recs = [
            harness_miner.CommitRecord(
                repo="org/alpha",
                sha="1111aaaa2222",
                date="2026-12-28",
                author="Dev",
                subject="Merge pull request #123 from org/bump",
                body_snippet="",
                url="https://example.com/1",
                buckets=("mcp_plugins",),
            ),
            harness_miner.CommitRecord(
                repo="org/beta",
                sha="3333bbbb4444",
                date="2026-12-29",
                author="Dev",
                subject="fix(mcp): drain stderr safely after invalid UTF-8 and avoid teardown deadlock",
                body_snippet="Prevents silent hangs when child MCP servers emit binary logs during close_all_sync.",
                url="https://example.com/2",
                buckets=("mcp_plugins", "recovery_retries"),
            ),
            harness_miner.CommitRecord(
                repo="org/gamma",
                sha="5555cccc6666",
                date="2026-12-27",
                author="Dev",
                subject="perf(context): size compaction trigger dynamically from active model context window",
                body_snippet="Avoids premature truncation on 96k online models and overflow on 32k local models.",
                url="https://example.com/3",
                buckets=("context_kv_cache", "memory_compaction"),
            ),
        ]

        # Noise filtered out by default; high-signal fix/perf commits float to the top
        top = harness_ranker.rank_commits(recs, limit=10, hide_noise=True)
        self.assertEqual(len(top), 2)
        self.assertGreater(top[0][0], 50.0)

        # Persistent voting boosts chosen commit and preserves design notes
        votes: dict = {}
        ok, msg = harness_ranker.apply_vote(recs, votes, "5555", "up", note="Add dynamic trigger to Prometheus compact()")
        self.assertTrue(ok, msg)
        ranked_v = harness_ranker.rank_commits(recs, limit=10, votes=votes)
        self.assertEqual(ranked_v[0][2].sha, "5555cccc6666")
        self.assertIn("vote:+1", ranked_v[0][1])

        md = harness_ranker.distill_philosopher_stone(recs, votes, top_per_bucket=3, top_overall=5)
        self.assertIn("# The Philosopher's Stone", md)
        self.assertIn("## Upvoted Hall of Fame", md)
        self.assertIn("Add dynamic trigger to Prometheus compact()", md)


if __name__ == "__main__":
    unittest.main()
