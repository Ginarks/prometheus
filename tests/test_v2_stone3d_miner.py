"""Unit tests for the 3D Character Philosopher's Stone miner & prior_art `| 3d` routing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from engine import prior_art
from scripts import sail, stone3d_miner
from scripts.harness_miner import CommitRecord


class Stone3DMinerTests(unittest.TestCase):
    def test_classify_score_and_distill_3d_stone(self):
        b = stone3d_miner.classify_3d_text(
            "fix(hair): add SDF capsule collision and Marschner anisotropic specular shader"
        )
        self.assertIn("hair_strands", b)
        self.assertIn("collision_physics", b)
        self.assertIn("shaders_rendering", b)

        recs = [
            CommitRecord(
                repo="hyz317/HairDeck",
                sha="aaa111222333",
                date="2026-08-10",
                author="dev",
                subject="fix(hair): resolve neck penetration via capsule SDF collision",
                body_snippet="Uses Bishop parallel-transport frames and pushes tips outside body collider.",
                url="https://github.com/hyz317/HairDeck/commit/aaa111222333",
                buckets=stone3d_miner.classify_3d_text(
                    "fix(hair): resolve neck penetration via capsule SDF collision Uses Bishop parallel-transport frames"
                ),
                source="github_3d",
            ),
            CommitRecord(
                repo="demo/noise",
                sha="bbb444555666",
                date="2026-08-11",
                author="bot",
                subject="Merge pull request #99 from demo/bump",
                body_snippet="",
                url="https://github.com/demo/noise/commit/bbb444555666",
                buckets=("hair_strands",),
                source="github_3d",
            ),
        ]
        sc_good, tags_good = stone3d_miner.score_3d_commit(recs[0])
        sc_noise, tags_noise = stone3d_miner.score_3d_commit(recs[1])
        self.assertGreater(sc_good, sc_noise)
        self.assertIn("noise", tags_noise)
        self.assertNotIn("noise", tags_good)

        md, summary = stone3d_miner.distill_3d_stone(
            recs,
            {
                "hyz317/HairDeck": {
                    "repo": "hyz317/HairDeck",
                    "stars": 500,
                    "language": "Python",
                    "license": "Apache-2.0",
                    "description": "Procedural hair cards generator",
                }
            },
        )
        self.assertEqual(summary["total_commits"], 2)
        self.assertIn("hyz317/HairDeck", md)
        self.assertIn("collision_physics", md)
        self.assertNotIn("Merge pull request #99", md)

    def test_prior_art_parses_3d_corpus_selector(self):
        parsed = prior_art.parse_prior_art_arg("hair collision | 3d | bucket:collision_physics | limit:5")
        self.assertEqual(parsed["corpus"], "3d")
        self.assertEqual(parsed["bucket"], "collision_physics")
        self.assertEqual(parsed["limit"], 5)
        self.assertEqual(parsed["query"], "hair collision")

        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "commits.jsonl"
            cp.write_text(
                json.dumps(
                    {
                        "repo": "hyz317/HairDeck",
                        "sha": "1234abcd",
                        "date": "2026-09-01",
                        "author": "a",
                        "subject": "feat(hair): marschner shading and neck collider",
                        "body_snippet": "",
                        "url": "https://example.com",
                        "buckets": ["hair_strands", "collision_physics"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out = prior_art.native_prior_art(
                "marschner | 3d | limit:3",
                online_mode="offline",
                commits_path=cp,
                votes_path=Path(tmp) / "votes.json",
            )
            self.assertIn("offline 3d $0", out)
            self.assertIn("hyz317/HairDeck", out)

    def test_general_sail_generic_preset_and_multi_corpus_discovery(self):
        tags = sail.classify_generic("fix(shader/hair): handle NaN tangent normal during bake")
        self.assertIn("fix", tags)
        self.assertIn("shader", tags)
        self.assertIn("hair", tags)

        rec_good = CommitRecord(
            repo="org/shaders",
            sha="1111aaaa2222",
            date="2026-06-01",
            author="dev",
            subject="fix(shader): avoid NaN normal during bake",
            body_snippet="Adds epsilon guard and regression benchmark for edge cases.",
            url="https://example.com/1",
            buckets=tags,
            source="sail:generic",
        )
        rec_noise = CommitRecord(
            repo="org/shaders",
            sha="3333bbbb4444",
            date="2026-06-02",
            author="bot",
            subject="Merge pull request #12 from org/patch",
            body_snippet="",
            url="https://example.com/2",
            buckets=(),
            source="sail:generic",
        )
        sc_good, _ = sail.score_generic_commit(rec_good)
        sc_noise, t_noise = sail.score_generic_commit(rec_noise)
        self.assertGreater(sc_good, sc_noise)
        self.assertIn("noise", t_noise)

        md, summary = sail.distill_sail_stone("shader_lab", [rec_good, rec_noise], {})
        self.assertEqual(summary["total_commits"], 2)
        self.assertIn("shader_lab", md)
        self.assertIn("avoid NaN normal", md)
        self.assertNotIn("Merge pull request #12", md)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "harness_commits").mkdir()
            (base / "harness_commits" / "commits.jsonl").write_text(json.dumps(rec_good.to_dict()) + "\n", encoding="utf-8")
            (base / "stones" / "custom_audio").mkdir(parents=True)
            (base / "stones" / "custom_audio" / "commits.jsonl").write_text(json.dumps(rec_good.to_dict()) + "\n", encoding="utf-8")
            found = sail.list_local_corpora(base)
            self.assertEqual(sorted(found.keys()), ["custom_audio", "harness"])

        p_all = prior_art.parse_prior_art_arg("tangent bake | corpus:all | limit:5")
        self.assertEqual(p_all["corpus"], "all")
        self.assertEqual(p_all["query"], "tangent bake")
        self.assertEqual(p_all["limit"], 5)


if __name__ == "__main__":
    unittest.main()
