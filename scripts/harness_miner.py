#!/usr/bin/env python3
"""GitHub Harness Commit Miner — sail agent/AI/learning harness repos and compare patterns to Prometheus.

Stdlib-only, resumable, offline-reanalyzable miner that:
  1. Fetches commits from a curated fleet of open-source harness repos (plus optional
     `--repo owner/name` and `--discover "<query>"` via GitHub Search API).
  2. Filters and classifies every commit into Prometheus-comparable harness capability buckets
     (`tool_calling`, `context_kv_cache`, `memory_compaction`, `planning_exec`,
     `verification_tests`, `subagents_swarm`, `sandbox_security`, `mcp_plugins`,
     `prompt_system`, `teaching_learning`, `tui_ux_keys`, `routing_local_models`,
     `vision_multimodal`, `recovery_retries`, `git_worktree`, `eval_benchmark`).
  3. Persists commits incrementally as JSONL (resumable, deduplicated by `repo@sha`) and
     tracks rate limits politely (honors `GITHUB_TOKEN` / `GH_TOKEN`).
  4. Compares remote commit patterns directly against Prometheus's local `git log` and
     outputs a crisp Markdown/JSON gap report (`--report`).

Examples:
  python3 scripts/harness_miner.py --list-repos
  python3 scripts/harness_miner.py --repo amosblomqvist/learnharness --max-pages 3 --compare-local .
  python3 scripts/harness_miner.py --discover "agent harness" --max-repos 8 --max-pages 2 --compare-local .
  python3 scripts/harness_miner.py --offline-report --compare-local . --out-report data/harness_report.md
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import datetime as _dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_OUT_DIR = Path("data/harness_commits")

DEFAULT_HARNESS_REPOS: tuple[str, ...] = (
    "amosblomqvist/learnharness",
    "LocalMaxxer/LocalMaxxer",
    "cline/cline",
    "All-Hands-AI/OpenHands",
    "block/goose",
    "openai/codex",
    "sst/opencode",
    "langchain-ai/langgraph",
    "modelcontextprotocol/python-sdk",
    "browser-use/browser-use",
)

FLEET_100_QUERIES: tuple[str, ...] = (
    "agent harness",
    "coding agent cli",
    "ai coding assistant",
    "mcp server",
    "llm agent framework",
    "autonomous coding agent",
    "computer use agent",
    "local llm agent",
    "agent memory framework",
    "multi agent orchestration",
)

# Ordered capability buckets shared across remote GitHub commits and local Prometheus git log.
CAPABILITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tool_calling", re.compile(r"\b(tool[_ -]?call|function[_ -]?call|tool[_ -]?use|tool[_ -]?norm|tool[_ -]?schema|gbnf|grammar|json[_ -]?schema|structured[_ -]?output)\b", re.I)),
    ("context_kv_cache", re.compile(r"\b(kv[_ -]?cache|prompt[_ -]?cache|prefix[_ -]?cache|cache[_ -]?hit|context[_ -]?window|context[_ -]?budget|token[_ -]?limit|truncat|repo[_ -]?map|codemap|pagerank)\b", re.I)),
    ("memory_compaction", re.compile(r"\b(memory|memories|compact|compaction|summariz|recall|consolidat|lesson|rag|fts5|embedding|episodic|reflection|reflexion)\b", re.I)),
    ("planning_exec", re.compile(r"\b(plan|planner|step[_ -]?exec|orchestrat|harness|loop|workflow|state[_ -]?machine|checkpoint|resume|turn[_ -]?limit|subturn)\b", re.I)),
    ("verification_tests", re.compile(r"\b(verif|lint|typecheck|lsp|diag|ast|auto[_ -]?test|diff[_ -]?critic|guardrail|assert|property[_ -]?based|regression)\b", re.I)),
    ("subagents_swarm", re.compile(r"\b(subagent|sub[_ -]?agent|swarm|multi[_ -]?agent|parallel|worker|delegate|spawn|race|best[_ -]?of|wave)\b", re.I)),
    ("sandbox_security", re.compile(r"\b(sandbox|bwrap|bubblewrap|docker|container|permission|policy|approval|allowlist|denylist|secret|redact|scrub|vpn|tor|tee|incognito|privacy)\b", re.I)),
    ("mcp_plugins", re.compile(r"\b(mcp|plugin|extension|hook|skill|server[_ -]?protocol|stdio|sse)\b", re.I)),
    ("prompt_system", re.compile(r"\b(system[_ -]?prompt|prompt|instruction|agents\.md|claude\.md|prometheus\.md|template|persona|few[_ -]?shot)\b", re.I)),
    ("teaching_learning", re.compile(r"\b(teach|tutor|lesson|quiz|drill|dojo|knowledge[_ -]?graph|proposition|socratic|curriculum|hint|probe|repair|mastery|pedagog)\b", re.I)),
    ("tui_ux_keys", re.compile(r"\b(tui|terminal|prompt|keybind|keymap|vim|scroll|wrap|autocomplete|completer|palette|ansi|rich|markdown|clipboard|paste|undo|cursor|resize|dock)\b", re.I)),
    ("routing_local_models", re.compile(r"\b(router|routing|fallback|tier|llama\.cpp|llama[_ -]?server|ollama|vllm|vulkan|gguf|moe|offload|quant|reasoning[_ -]?effort|thinking|power|watt|speculative|ngram)\b", re.I)),
    ("vision_multimodal", re.compile(r"\b(vision|vlm|image|screenshot|ocr|multimodal|preview|kitty|sixel|mesh|glb|blender|3d|pbr|texture|voice|whisper|stt|tts)\b", re.I)),
    ("recovery_retries", re.compile(r"\b(retry|retries|backoff|circuit[_ -]?breaker|timeout|fallback|recover|rollback|repair|self[_ -]?heal|stalled|hang|deadlock|rate[_ -]?limit)\b", re.I)),
    ("git_worktree", re.compile(r"\b(worktree|git[_ -]?diff|git[_ -]?commit|git[_ -]?branch|git[_ -]?merge|rebase|stash|cherry[_ -]?pick|apply[_ -]?patch)\b", re.I)),
    ("eval_benchmark", re.compile(r"\b(eval|benchmark|swe[_ -]?bench|score|metric|trace|telemetry|trajectory|dataset|ab[_ -]?test)\b", re.I)),
)

HARNESS_SIGNAL_RE = re.compile(
    r"\b(harness|agent|tool|prompt|context|cache|memory|compact|plan|loop|sandbox|"
    r"permission|hook|mcp|subagent|swarm|retry|timeout|backoff|fallback|verify|"
    r"eval|benchmark|trace|teach|tutor|lesson|knowledge[_ -]?graph|router|local|gguf|"
    r"tui|keybind|vim|wrap|scroll|autocomplete|palette|worktree|diff|patch|vision|ocr)\b",
    re.I,
)


@dataclass(frozen=True)
class CommitRecord:
    """Normalized commit row stored in JSONL for cross-repo harness analysis."""

    repo: str
    sha: str
    date: str
    author: str
    subject: str
    body_snippet: str
    url: str
    buckets: tuple[str, ...]
    source: str = "github"  # "github" | "local"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "sha": self.sha,
            "date": self.date,
            "author": self.author,
            "subject": self.subject,
            "body_snippet": self.body_snippet,
            "url": self.url,
            "buckets": list(self.buckets),
            "source": self.source,
        }


def classify_commit_text(text: str) -> tuple[str, ...]:
    """Tag a commit message into all matching Prometheus-comparable capability buckets."""
    hay = text or ""
    matched = [name for name, pat in CAPABILITY_PATTERNS if pat.search(hay)]
    return tuple(matched)


def is_harness_related(subject: str, body: str = "", extra_re: re.Pattern[str] | None = None) -> bool:
    """Return True when a commit touches agent/AI/learning harness engineering."""
    hay = f"{subject}\n{body}"
    if extra_re is not None and not extra_re.search(hay):
        return False
    return bool(classify_commit_text(hay) or HARNESS_SIGNAL_RE.search(hay))


def _github_headers(token: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "prometheus-harness-miner/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    eff = (token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if eff:
        headers["Authorization"] = f"Bearer {eff}"
    return headers


def github_get_json(
    url: str,
    *,
    token: str = "",
    timeout: float = 20.0,
    opener: Any = None,
) -> tuple[Any, dict[str, str]]:
    """Fetch JSON from GitHub REST API, returning `(data, response_headers_lower)`."""
    req = urllib.request.Request(url, headers=_github_headers(token), method="GET")
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
        return json.loads(raw), hdrs


def discover_harness_repos(
    query: str,
    *,
    max_repos: int = 10,
    token: str = "",
    opener: Any = None,
) -> list[str]:
    """Search GitHub for popular repositories matching a harness query."""
    q = urllib.parse.quote(query.strip())
    per = max(1, min(50, int(max_repos)))
    url = f"https://api.github.com/search/repositories?q={q}&sort=stars&order=desc&per_page={per}"
    data, _ = github_get_json(url, token=token, opener=opener)
    items = data.get("items") or [] if isinstance(data, dict) else []
    repos: list[str] = []
    for it in items:
        full = str(it.get("full_name") or "").strip()
        if full and "/" in full and full not in repos:
            repos.append(full)
    return repos[:max_repos]


def fetch_repo_commits(
    repo: str,
    *,
    max_pages: int = 3,
    per_page: int = 100,
    since_iso: str = "",
    harness_only: bool = True,
    extra_match: re.Pattern[str] | None = None,
    token: str = "",
    sleep_sec: float = 0.25,
    opener: Any = None,
) -> tuple[list[CommitRecord], dict[str, Any]]:
    """Fetch paginated commits from `owner/name` politely and return `(records, meta)`."""
    clean_repo = (repo or "").strip().strip("/")
    records: list[CommitRecord] = []
    meta: dict[str, Any] = {
        "repo": clean_repo,
        "pages_fetched": 0,
        "raw_commits": 0,
        "matched_commits": 0,
        "error": "",
        "rate_remaining": None,
    }
    if "/" not in clean_repo:
        meta["error"] = f"invalid repo '{clean_repo}' (expected owner/name)"
        return records, meta

    per = max(1, min(100, int(per_page)))
    for page in range(1, max(1, int(max_pages)) + 1):
        params = {"per_page": str(per), "page": str(page)}
        if since_iso:
            params["since"] = since_iso
        url = f"https://api.github.com/repos/{clean_repo}/commits?{urllib.parse.urlencode(params)}"
        try:
            data, hdrs = github_get_json(url, token=token, opener=opener)
        except urllib.error.HTTPError as exc:
            detail = f"HTTP {exc.code}"
            if exc.code == 403:
                detail += " (rate limited — set GITHUB_TOKEN)"
            elif exc.code == 404:
                detail += " (repo not found or private)"
            meta["error"] = detail
            break
        except Exception as exc:
            meta["error"] = str(exc)
            break

        meta["pages_fetched"] += 1
        rem = hdrs.get("x-ratelimit-remaining")
        if rem is not None and str(rem).isdigit():
            meta["rate_remaining"] = int(rem)
        if not isinstance(data, list) or not data:
            break

        meta["raw_commits"] += len(data)
        for item in data:
            if not isinstance(item, dict):
                continue
            sha = str(item.get("sha") or "")[:12]
            cobj = item.get("commit") or {}
            msg = str(cobj.get("message") or "").strip()
            lines = msg.splitlines()
            subject = lines[0].strip() if lines else ""
            body = "\n".join(lines[1:]).strip()
            if harness_only and not is_harness_related(subject, body, extra_match):
                continue
            if not harness_only and extra_match is not None and not extra_match.search(msg):
                continue
            author_obj = cobj.get("author") or {}
            date = str(author_obj.get("date") or "")[:10]
            author = str(author_obj.get("name") or "")[:40]
            html_url = str(item.get("html_url") or f"https://github.com/{clean_repo}/commit/{sha}")
            buckets = classify_commit_text(msg)
            records.append(
                CommitRecord(
                    repo=clean_repo,
                    sha=sha,
                    date=date,
                    author=author,
                    subject=subject[:180],
                    body_snippet=" ".join(body.split())[:220],
                    url=html_url,
                    buckets=buckets,
                    source="github",
                )
            )

        if len(data) < per:
            break
        if meta["rate_remaining"] is not None and meta["rate_remaining"] <= 2:
            meta["error"] = "paused early (rate limit nearly exhausted — set GITHUB_TOKEN)"
            break
        if sleep_sec > 0 and page < max_pages:
            time.sleep(sleep_sec)

    meta["matched_commits"] = len(records)
    return records, meta


def load_jsonl_records(path: Path) -> list[CommitRecord]:
    """Load previously mined commit records from JSONL safely."""
    if not path.is_file():
        return []
    out: list[CommitRecord] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict) or not d.get("repo") or not d.get("sha"):
            continue
        out.append(
            CommitRecord(
                repo=str(d["repo"]),
                sha=str(d["sha"]),
                date=str(d.get("date") or ""),
                author=str(d.get("author") or ""),
                subject=str(d.get("subject") or ""),
                body_snippet=str(d.get("body_snippet") or ""),
                url=str(d.get("url") or ""),
                buckets=tuple(str(b) for b in (d.get("buckets") or ())),
                source=str(d.get("source") or "github"),
            )
        )
    return out


def save_jsonl_records_dedup(path: Path, new_records: list[CommitRecord]) -> tuple[int, int]:
    """Merge `new_records` into `path` deduplicated by `(repo, sha)`. Returns `(added, total)`."""
    existing = load_jsonl_records(path)
    by_key: dict[tuple[str, str], CommitRecord] = {(r.repo, r.sha): r for r in existing}
    before = len(by_key)
    for rec in new_records:
        by_key[(rec.repo, rec.sha)] = rec
    all_recs = sorted(by_key.values(), key=lambda r: (r.date, r.repo, r.sha), reverse=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.to_dict(), ensure_ascii=False) for r in all_recs]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(all_recs) - before, len(all_recs)


def scan_local_git_commits(repo_dir: Path, *, max_count: int = 1000) -> list[CommitRecord]:
    """Scan local git history (e.g. Prometheus) using the exact same capability classifier."""
    sep = "\x1f"
    rec_sep = "\x1e"
    fmt = f"%h{sep}%ad{sep}%an{sep}%s{sep}%b{rec_sep}"
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "log", f"-n{max(1, int(max_count))}", "--date=short", f"--pretty=format:{fmt}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed in {repo_dir}: {(proc.stderr or '').strip()}")
    label = repo_dir.resolve().name
    records: list[CommitRecord] = []
    for chunk in proc.stdout.split(rec_sep):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(sep, 4)
        if len(parts) < 4:
            continue
        sha, date, author, subject = [p.strip() for p in parts[:4]]
        body = parts[4].strip() if len(parts) > 4 else ""
        msg = f"{subject}\n{body}"
        buckets = classify_commit_text(msg)
        records.append(
            CommitRecord(
                repo=f"local:{label}",
                sha=sha,
                date=date,
                author=author[:40],
                subject=subject[:180],
                body_snippet=" ".join(body.split())[:220],
                url="",
                buckets=buckets,
                source="local",
            )
        )
    return records


def build_comparison_summary(
    remote_records: list[CommitRecord],
    local_records: list[CommitRecord] | None = None,
) -> dict[str, Any]:
    """Aggregate bucket counts/shares across remote harness repos and compare with local Prometheus."""
    remote_buckets: Counter[str] = Counter()
    by_repo: dict[str, int] = defaultdict(int)
    samples_by_bucket: dict[str, list[dict[str, str]]] = defaultdict(list)

    for rec in remote_records:
        by_repo[rec.repo] += 1
        for b in rec.buckets:
            remote_buckets[b] += 1
            if len(samples_by_bucket[b]) < 5 and rec.subject:
                samples_by_bucket[b].append(
                    {"repo": rec.repo, "sha": rec.sha, "date": rec.date, "subject": rec.subject, "url": rec.url}
                )

    remote_tagged_total = sum(1 for r in remote_records if r.buckets)
    local_buckets: Counter[str] = Counter()
    local_tagged_total = 0
    if local_records is not None:
        for rec in local_records:
            for b in rec.buckets:
                local_buckets[b] += 1
        local_tagged_total = sum(1 for r in local_records if r.buckets)

    bucket_names = [name for name, _ in CAPABILITY_PATTERNS]
    rows: list[dict[str, Any]] = []
    for b in bucket_names:
        rc = remote_buckets.get(b, 0)
        lc = local_buckets.get(b, 0)
        r_pct = (100.0 * rc / remote_tagged_total) if remote_tagged_total else 0.0
        l_pct = (100.0 * lc / local_tagged_total) if local_tagged_total else 0.0
        rows.append(
            {
                "bucket": b,
                "remote_count": rc,
                "remote_pct": round(r_pct, 1),
                "local_count": lc,
                "local_pct": round(l_pct, 1),
                "delta_pct": round(l_pct - r_pct, 1),
                "samples": samples_by_bucket.get(b, []),
            }
        )
    rows.sort(key=lambda r: (r["remote_count"], r["local_count"]), reverse=True)
    return {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "remote_commits": len(remote_records),
        "remote_tagged": remote_tagged_total,
        "remote_repos": dict(sorted(by_repo.items(), key=lambda kv: kv[1], reverse=True)),
        "local_commits": len(local_records) if local_records is not None else 0,
        "local_tagged": local_tagged_total,
        "buckets": rows,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean Prometheus-vs-Ecosystem Markdown comparison report."""
    has_local = summary.get("local_commits", 0) > 0
    lines = [
        "# Harness Commit Benchmark Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Remote commits analyzed: **{summary['remote_commits']}** ({summary['remote_tagged']} bucket-tagged across **{len(summary['remote_repos'])}** repos)",
    ]
    if has_local:
        lines.append(
            f"- Local Prometheus commits analyzed: **{summary['local_commits']}** ({summary['local_tagged']} bucket-tagged)"
        )
    lines.append("")

    if summary["remote_repos"]:
        lines.append("## Repositories Sampled")
        lines.append("")
        lines.append("| Repo | Matched Commits |")
        lines.append("|---|---:|")
        for repo, cnt in summary["remote_repos"].items():
            lines.append(f"| `{repo}` | {cnt} |")
        lines.append("")

    lines.append("## Capability Bucket Comparison")
    lines.append("")
    if has_local:
        lines.append("| Bucket | Remote # | Remote % | Prometheus # | Prometheus % | Delta (Local - Remote) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in summary["buckets"]:
            if row["remote_count"] == 0 and row["local_count"] == 0:
                continue
            sign = "+" if row["delta_pct"] > 0 else ""
            lines.append(
                f"| `{row['bucket']}` | {row['remote_count']} | {row['remote_pct']:.1f}% "
                f"| {row['local_count']} | {row['local_pct']:.1f}% | {sign}{row['delta_pct']:.1f}% |"
            )
    else:
        lines.append("| Bucket | Remote # | Remote % |")
        lines.append("|---|---:|---:|")
        for row in summary["buckets"]:
            if row["remote_count"] == 0:
                continue
            lines.append(f"| `{row['bucket']}` | {row['remote_count']} | {row['remote_pct']:.1f}% |")
    lines.append("")

    # Highlight biggest potential blind spots where remote share > local share.
    if has_local and summary["remote_tagged"] > 0:
        gaps = [r for r in summary["buckets"] if r["remote_count"] > 0 and r["delta_pct"] <= -5.0]
        gaps.sort(key=lambda r: r["delta_pct"])
        if gaps:
            lines.append("## Largest Opportunity Gaps (Ecosystem > Prometheus)")
            lines.append("")
            for g in gaps[:5]:
                lines.append(f"### `{g['bucket']}` ({g['remote_pct']:.1f}% remote vs {g['local_pct']:.1f}% local)")
                for s in g["samples"][:4]:
                    lines.append(f"- `{s['repo']}` `{s['date']}` — {s['subject']} (`{s['sha']}`)")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mine GitHub repos for harness-related commits and compare to Prometheus.")
    p.add_argument("--repo", action="append", default=[], help="GitHub repo owner/name (repeatable).")
    p.add_argument("--default-fleet", action="store_true", help="Mine the built-in curated harness repo fleet.")
    p.add_argument("--fleet-100", action="store_true", help="Multi-query GitHub discovery to mine up to ~100 top harness repos.")
    p.add_argument("--skip-existing", action="store_true", help="Skip repos already present in commits.jsonl (fast incremental expansion).")
    p.add_argument("--list-repos", action="store_true", help="List built-in harness repos and exit.")
    p.add_argument("--discover", default="", help="GitHub repo search query to discover additional harness repos.")
    p.add_argument("--max-repos", type=int, default=8, help="Max repos to pull from --discover (default 8; 100 with --fleet-100).")
    p.add_argument("--max-pages", type=int, default=3, help="Max commit pages per repo (100 commits/page).")
    p.add_argument("--since", default="", help="Only fetch commits since ISO date/timestamp (e.g. 2025-01-01).")
    p.add_argument("--match", default="", help="Extra regex filter applied to commit messages.")
    p.add_argument("--all-commits", action="store_true", help="Keep all commits instead of filtering harness-related.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for commits.jsonl & state.")
    p.add_argument("--compare-local", default="", help="Path to local git repo (e.g. '.') to compare against.")
    p.add_argument("--offline-report", action="store_true", help="Skip network; rebuild report from existing commits.jsonl.")
    p.add_argument("--out-report", type=Path, default=None, help="Write Markdown report to this path.")
    p.add_argument("--out-json", type=Path, default=None, help="Write structured JSON summary to this path.")
    p.add_argument("--sleep", type=float, default=0.25, help="Polite delay between API pages (seconds).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list_repos:
        print("Built-in curated harness fleet:")
        for r in DEFAULT_HARNESS_REPOS:
            print(f"  - {r}")
        return 0

    out_dir: Path = args.out_dir
    jsonl_path = out_dir / "commits.jsonl"
    extra_re = re.compile(args.match, re.I) if args.match else None

    if not args.offline_report:
        existing_repos = {r.repo for r in load_jsonl_records(jsonl_path)} if args.skip_existing else set()
        repos: list[str] = list(args.repo or [])
        if args.default_fleet or args.fleet_100 or (not repos and not args.discover):
            for r in DEFAULT_HARNESS_REPOS:
                if r not in repos:
                    repos.append(r)
        if args.fleet_100:
            target_total = max(len(repos), 100 if args.max_repos == 8 else int(args.max_repos))
            per_q = max(10, min(25, (target_total // len(FLEET_100_QUERIES)) + 5))
            print(f"[fleet-100] sailing {len(FLEET_100_QUERIES)} discovery queries (target={target_total} repos)...")
            for q in FLEET_100_QUERIES:
                if len(repos) >= target_total:
                    break
                try:
                    found = discover_harness_repos(q, max_repos=per_q)
                except Exception as exc:
                    print(f"  [warn] query {q!r} failed: {exc}")
                    continue
                added_q = 0
                for r in found:
                    if r not in repos and len(repos) < target_total:
                        repos.append(r)
                        added_q += 1
                print(f"  [{q}] +{added_q} repos (total={len(repos)})", flush=True)
        if args.discover:
            print(f"[discover] searching GitHub for {args.discover!r} (max {args.max_repos})...")
            found = discover_harness_repos(args.discover, max_repos=args.max_repos)
            for r in found:
                if r not in repos:
                    repos.append(r)
            print(f"[discover] found {len(found)} repo(s)")

        if existing_repos:
            skipped = [r for r in repos if r in existing_repos]
            repos = [r for r in repos if r not in existing_repos]
            if skipped:
                print(f"[skip-existing] skipping {len(skipped)} already-mined repo(s); sailing {len(repos)} new repo(s)")

        all_new: list[CommitRecord] = []
        for idx, repo in enumerate(repos, 1):
            print(f"[sail {idx}/{len(repos)}] {repo} (max_pages={args.max_pages})...", flush=True)
            recs, meta = fetch_repo_commits(
                repo,
                max_pages=args.max_pages,
                since_iso=args.since,
                harness_only=(not args.all_commits),
                extra_match=extra_re,
                sleep_sec=args.sleep,
            )
            all_new.extend(recs)
            note = f" | err={meta['error']}" if meta["error"] else ""
            rem = f" | rate_rem={meta['rate_remaining']}" if meta["rate_remaining"] is not None else ""
            print(f"  -> {meta['matched_commits']}/{meta['raw_commits']} matched ({meta['pages_fetched']}p){rem}{note}")
            # Checkpoint every 10 repos so long fleet-100 runs never lose progress!
            if idx % 10 == 0 and all_new:
                added_cp, total_cp = save_jsonl_records_dedup(jsonl_path, all_new)
                all_new.clear()
                print(f"  [checkpoint] +{added_cp} saved ({total_cp} total)", flush=True)

        added, total = save_jsonl_records_dedup(jsonl_path, all_new)
        print(f"[store] +{added} new commits -> {jsonl_path} ({total} total deduplicated)")

    remote_records = load_jsonl_records(jsonl_path)
    local_records = None
    if args.compare_local:
        local_records = scan_local_git_commits(Path(args.compare_local))
        print(f"[local] scanned {len(local_records)} commits from {args.compare_local}")

    summary = build_comparison_summary(remote_records, local_records)
    md = render_markdown_report(summary)

    report_path = args.out_report or (out_dir / "report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[report] wrote {report_path}")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
