#!/usr/bin/env python3
"""Philosopher's Stone Harness Ranker — score, rank, upvote, and distill mined GitHub harness commits.

Reads `data/harness_commits/commits.jsonl` (produced by `scripts/harness_miner.py`) and keeps a
separate persistent votes/notes ledger (`data/harness_commits/votes.json`) so re-mining never
erases your curated upvotes, downvotes, or design notes.

Features:
  - Deterministic engineering-signal scorer (rewards concrete `fix`/`feat`/`perf`/`refactor`
    commits, informative bodies, high-leverage reliability/MCP/cache/context/harness keywords,
    and penalizes merge/release/bump/typo noise).
  - Upvote / downvote / clear votes with optional notes (`vote <sha> up|down|clear --note "..."`).
  - Ranked shortlist by bucket (`top --bucket mcp_plugins --limit 20`) or overall across all repos.
  - Distills a curated Markdown "Philosopher's Stone" blueprint combining top-ranked commits,
    your upvoted picks, and a cross-repo consensus matrix (`distill --out ...`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as _dt
import json
from pathlib import Path
import re
from typing import Any

import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.harness_miner import CAPABILITY_PATTERNS, CommitRecord, load_jsonl_records

DEFAULT_COMMITS_PATH = Path("data/harness_commits/commits.jsonl")
DEFAULT_VOTES_PATH = Path("data/harness_commits/votes.json")

_NOISE_RE = re.compile(
    r"^(merge pull request|merge branch|merge remote|chore\(release\)|release\b|bump\b|version\b|"
    r"docs?\b.*typo|style\b|lint\b|fmt\b|format\b|ci\b.*cache|update changelog|revert\b)",
    re.I,
)
_CONV_HIGH_RE = re.compile(r"^(fix|feat|perf|refactor|sec|security)(\([^)]+\))?!?:", re.I)
_TECH_DEPTH_RE = re.compile(
    r"\b(deadlock|race condition|stale|teardown|idempoten|utf-?8|truncat|oom|leak|backoff|"
    r"circuit.?breaker|fallback|replay|deterministic|atomic|sandbox|isolation|permission|"
    r"kv.?cache|prefix.?cache|compaction|summariz|context.?window|token.?budget|schema|"
    r"tool.?name|stderr|stdio|timeout|retry.?id|durable|checkpoint|resume|rollback|"
    r"property.?based|regression|benchmark|eval|subagent|worktree|toolbox|plugin|hook|"
    r"knowledge.?graph|proposition|curriculum|drift|quant|offload|vulkan|moe)\b",
    re.I,
)
_HIGH_LEVERAGE_BUCKETS = frozenset(
    {
        "mcp_plugins",
        "recovery_retries",
        "context_kv_cache",
        "memory_compaction",
        "tool_calling",
        "subagents_swarm",
        "sandbox_security",
        "teaching_learning",
        "routing_local_models",
    }
)


def load_votes(path: Path = DEFAULT_VOTES_PATH) -> dict[str, dict[str, Any]]:
    """Load persistent `{sha_key: {vote: int, note: str, repo: str, subject: str, updated_at: str}}`."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_votes(votes: dict[str, dict[str, Any]], path: Path = DEFAULT_VOTES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(votes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def score_commit(rec: CommitRecord, *, votes: dict[str, dict[str, Any]] | None = None) -> tuple[float, list[str]]:
    """Compute a 0..100+ engineering-signal score and concise rationale tags for one commit."""
    subj = (rec.subject or "").strip()
    body = (rec.body_snippet or "").strip()
    hay = f"{subj}\n{body}"
    score = 20.0
    tags: list[str] = []

    if _NOISE_RE.search(subj):
        score -= 35.0
        tags.append("noise")

    m_conv = _CONV_HIGH_RE.match(subj)
    if m_conv:
        kind = m_conv.group(1).lower()
        bonus = {"perf": 16.0, "sec": 18.0, "security": 18.0, "fix": 14.0, "feat": 12.0, "refactor": 10.0}.get(kind, 8.0)
        score += bonus
        tags.append(kind)

    depth_hits = {m.group(0).lower() for m in _TECH_DEPTH_RE.finditer(hay)}
    if depth_hits:
        add = min(30.0, len(depth_hits) * 7.5)
        score += add
        tags.extend(sorted(depth_hits)[:3])

    if len(body) >= 40:
        score += 10.0
        tags.append("explained")
    elif len(body) >= 15:
        score += 4.0

    hl_buckets = [b for b in rec.buckets if b in _HIGH_LEVERAGE_BUCKETS]
    if hl_buckets:
        score += min(16.0, len(hl_buckets) * 6.0)

    # Recency gentle boost (2026 commits float slightly above older history)
    if rec.date >= "2026-12-01":
        score += 6.0
    elif rec.date >= "2026-06-01":
        score += 3.0

    # User / agent upvotes strongly steer curation
    if votes:
        entry = votes.get(rec.sha) or votes.get(f"{rec.repo}@{rec.sha}")
        if entry:
            v = int(entry.get("vote") or 0)
            if v != 0:
                score += v * 25.0
                tags.append(f"vote:{v:+d}")
            if entry.get("note"):
                tags.append("noted")

    return round(score, 1), tags


def rank_commits(
    records: list[CommitRecord],
    *,
    bucket: str = "",
    repo: str = "",
    query: str = "",
    limit: int = 25,
    hide_noise: bool = True,
    only_voted: bool = False,
    votes: dict[str, dict[str, Any]] | None = None,
) -> list[tuple[float, list[str], CommitRecord]]:
    """Return sorted `[(score, tags, record), ...]` matching optional filters."""
    b_low = (bucket or "").strip().lower()
    r_low = (repo or "").strip().lower()
    q_low = (query or "").strip().lower()
    q_tokens = [tok for tok in re.split(r"\s+", q_low) if tok]

    ranked: list[tuple[float, list[str], CommitRecord]] = []
    partial_ranked: list[tuple[int, float, list[str], CommitRecord]] = []
    for rec in records:
        if b_low and b_low not in [x.lower() for x in rec.buckets]:
            continue
        if r_low and r_low not in rec.repo.lower():
            continue
        if only_voted:
            ent = (votes or {}).get(rec.sha) or (votes or {}).get(f"{rec.repo}@{rec.sha}")
            if not ent or not ent.get("vote"):
                continue
        hay = f"{rec.subject} {rec.body_snippet} {rec.repo} {' '.join(rec.buckets)}".lower()
        if q_tokens:
            hit_count = sum(1 for tok in q_tokens if tok in hay)
            if hit_count == 0:
                continue
            all_hit = hit_count == len(q_tokens)
        else:
            hit_count = 0
            all_hit = True
        sc, tags = score_commit(rec, votes=votes)
        if hide_noise and "noise" in tags and not only_voted:
            continue
        if all_hit:
            ranked.append((sc, tags, rec))
        else:
            partial_ranked.append((hit_count, sc, tags, rec))

    if ranked or not partial_ranked:
        ranked.sort(key=lambda item: (item[0], item[2].date, item[2].sha), reverse=True)
        return ranked[: max(1, int(limit))]
    partial_ranked.sort(key=lambda item: (item[0], item[1], item[3].date, item[3].sha), reverse=True)
    return [(sc, tags, rec) for _hits, sc, tags, rec in partial_ranked[: max(1, int(limit))]]


def apply_vote(
    records: list[CommitRecord],
    votes: dict[str, dict[str, Any]],
    sha_prefix: str,
    action: str,
    *,
    note: str = "",
) -> tuple[bool, str]:
    """Apply `up`, `down`, or `clear` vote to a commit matching `sha_prefix`."""
    pref = (sha_prefix or "").strip().lower()
    if len(pref) < 4:
        return False, "sha prefix must be at least 4 characters"
    matches = [r for r in records if r.sha.lower().startswith(pref)]
    if not matches:
        return False, f"no commit found matching sha prefix '{sha_prefix}'"
    if len(matches) > 1:
        exact = [r for r in matches if r.sha.lower() == pref]
        if len(exact) == 1:
            matches = exact
        else:
            return False, f"ambiguous prefix '{sha_prefix}' ({len(matches)} matches)"
    rec = matches[0]
    key = rec.sha
    if action == "clear":
        votes.pop(key, None)
        return True, f"cleared vote on {rec.repo}@{rec.sha} ({rec.subject[:60]})"
    cur = dict(votes.get(key) or {})
    delta = 1 if action == "up" else -1
    new_vote = max(-5, min(5, int(cur.get("vote") or 0) + delta))
    cur.update(
        {
            "vote": new_vote,
            "repo": rec.repo,
            "subject": rec.subject,
            "date": rec.date,
            "url": rec.url,
            "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )
    if note:
        cur["note"] = note.strip()
    votes[key] = cur
    return True, f"vote={new_vote:+d} on {rec.repo}@{rec.sha} — {rec.subject[:70]}"


def distill_philosopher_stone(
    records: list[CommitRecord],
    votes: dict[str, dict[str, Any]],
    *,
    top_per_bucket: int = 5,
    top_overall: int = 20,
) -> str:
    """Render a ranked, distilled 'Philosopher's Stone' Markdown playbook across all mined repos."""
    repos = sorted({r.repo for r in records})
    repo_counts = Counter(r.repo for r in records)
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    lines = [
        "# The Philosopher's Stone — Distilled Harness Patterns",
        "",
        f"- Generated: `{now}`",
        f"- Corpus: **{len(records)}** deduplicated harness commits across **{len(repos)}** repositories",
        f"- Curated votes/notes: **{len(votes)}**",
        "",
    ]

    # Upvoted Hall of Fame
    voted_rows = rank_commits(records, limit=30, hide_noise=False, only_voted=True, votes=votes)
    positive = [(s, t, r) for s, t, r in voted_rows if (votes.get(r.sha) or {}).get("vote", 0) > 0]
    if positive:
        lines.append("## Upvoted Hall of Fame (Your Picks)")
        lines.append("")
        for sc, _tags, rec in positive:
            vent = votes.get(rec.sha) or {}
            v_str = f"{int(vent.get('vote', 0)):+d}"
            note_str = f" — *{vent['note']}*" if vent.get("note") else ""
            lines.append(f"- **[{v_str} | score {sc}]** `{rec.repo}` `{rec.date}` — {rec.subject} (`{rec.sha}`){note_str}")
        lines.append("")

    # Overall Top Ranked Commits (signal-scored, noise filtered)
    top_all = rank_commits(records, limit=top_overall, hide_noise=True, votes=votes)
    lines.append(f"## Top {len(top_all)} Highest-Signal Harness Commits Overall")
    lines.append("")
    lines.append("| # | Score | Repo | Date | Commit | Buckets | SHA |")
    lines.append("|---:|---:|---|---|---|---|---|")
    for idx, (sc, _tags, rec) in enumerate(top_all, 1):
        clean_subj = rec.subject.replace("|", "\\|")[:95]
        bk = ", ".join(rec.buckets[:3])
        lines.append(f"| {idx} | **{sc:.1f}** | `{rec.repo}` | {rec.date} | {clean_subj} | `{bk}` | `{rec.sha}` |")
    lines.append("")

    # Per-Bucket Best Gems (with cross-repo diversity: max 2 per repo per bucket!)
    lines.append("## Best Gems by Capability Bucket")
    lines.append("")
    for bname, _ in CAPABILITY_PATTERNS:
        cands = rank_commits(records, bucket=bname, limit=top_per_bucket * 6, hide_noise=True, votes=votes)
        if not cands:
            continue
        picked: list[tuple[float, list[str], CommitRecord]] = []
        seen_repo: Counter[str] = Counter()
        for item in cands:
            if seen_repo[item[2].repo] >= 2:
                continue
            picked.append(item)
            seen_repo[item[2].repo] += 1
            if len(picked) >= top_per_bucket:
                break
        lines.append(f"### `{bname}`")
        for sc, tags, rec in picked:
            tag_txt = ", ".join(t for t in tags if t != "noise")[:42]
            lines.append(f"- **`{sc:.1f}`** `{rec.repo}` ({rec.date}) — {rec.subject} (`{rec.sha}`) *[{tag_txt}]*")
        lines.append("")

    lines.append("## Top Repos by Matched Commit Volume")
    lines.append("")
    lines.append("| Repo | Commits |")
    lines.append("|---|---:|")
    for repo_n, cnt in repo_counts.most_common(30):
        lines.append(f"| `{repo_n}` | {cnt} |")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rank, upvote, and distill mined GitHub harness commits.")
    p.add_argument("--commits", type=Path, default=DEFAULT_COMMITS_PATH)
    p.add_argument("--votes", type=Path, default=DEFAULT_VOTES_PATH)
    sub = p.add_subparsers(dest="cmd")

    pt = sub.add_parser("top", help="Show top-ranked commits overall or for a bucket.")
    pt.add_argument("--bucket", default="")
    pt.add_argument("--repo", default="")
    pt.add_argument("--query", default="")
    pt.add_argument("--limit", type=int, default=20)
    pt.add_argument("--include-noise", action="store_true")
    pt.add_argument("--only-voted", action="store_true")

    pv = sub.add_parser("vote", help="Upvote, downvote, or clear a commit vote (persisted separately).")
    pv.add_argument("sha", help="Commit SHA prefix (min 4 chars).")
    pv.add_argument("action", choices=("up", "down", "clear"))
    pv.add_argument("--note", default="", help="Optional design note explaining why this commit matters.")

    pd = sub.add_parser("distill", help="Generate the Philosopher's Stone Markdown playbook.")
    pd.add_argument("--out", type=Path, default=Path("data/harness_commits/philosopher_stone.md"))
    pd.add_argument("--per-bucket", type=int, default=5)
    pd.add_argument("--top-overall", type=int, default=20)

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    records = load_jsonl_records(args.commits)
    votes = load_votes(args.votes)

    if args.cmd == "vote":
        ok, msg = apply_vote(records, votes, args.sha, args.action, note=args.note)
        if ok:
            save_votes(votes, args.votes)
            print(f"[vote] {msg}")
            return 0
        print(f"[error] {msg}")
        return 1

    if args.cmd == "distill":
        md = distill_philosopher_stone(records, votes, top_per_bucket=args.per_bucket, top_overall=args.top_overall)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"[distill] wrote {args.out} ({len(records)} commits, {len(votes)} votes)")
        return 0

    # Default: `top`
    bucket = getattr(args, "bucket", "")
    repo = getattr(args, "repo", "")
    query = getattr(args, "query", "")
    limit = getattr(args, "limit", 20)
    include_noise = getattr(args, "include_noise", False)
    only_voted = getattr(args, "only_voted", False)
    ranked = rank_commits(
        records,
        bucket=bucket,
        repo=repo,
        query=query,
        limit=limit,
        hide_noise=(not include_noise),
        only_voted=only_voted,
        votes=votes,
    )
    if not ranked:
        print("No matching commits found.")
        return 0
    for idx, (sc, tags, rec) in enumerate(ranked, 1):
        bk = ",".join(rec.buckets[:3]) or "-"
        t_str = ",".join(tags[:4])
        print(f"{idx:2d}. [{sc:5.1f}] {rec.repo} ({rec.date}) {rec.sha} | {rec.subject}")
        print(f"    buckets={bk}  tags={t_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
