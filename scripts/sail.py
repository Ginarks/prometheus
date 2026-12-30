#!/usr/bin/env python3
"""General GitHub `sail` miner & distiller — sail any topic into a reusable local Philosopher's Stone corpus.

Reuses the shared GitHub API, dedup, and distillation helpers from `harness_miner.py` and
`stone3d_miner.py` while keeping all existing corpora (`data/harness_commits/`, `data/3d_stone/`)
intact and searchable alongside newly sailed corpora under `data/stones/<slug>/`.

Presets:
  - `generic` (default): domain-agnostic — tags commits from conventional scopes (`fix(foo):`)
    plus general engineering-signal scoring (no hardcoded domain buckets required).
  - `harness`: uses `harness_miner.CAPABILITY_PATTERNS`.
  - `3d`:      uses `stone3d_miner.CAPABILITY_3D_PATTERNS`.

Examples:
  python3 scripts/sail.py --list
  python3 scripts/sail.py "shader lighting marschner" --name hair_shaders --max-repos 15 --max-pages 2
  python3 scripts/sail.py --repo KhronosGroup/glTF --repo mikedh/trimesh --name gltf_ops
  python3 scripts/sail.py --offline-distill hair_shaders --preset 3d
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as _dt
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.parse

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.harness_miner import (
    CAPABILITY_PATTERNS as HARNESS_PATTERNS,
    CommitRecord,
    classify_commit_text,
    discover_harness_repos,
    github_get_json,
    load_jsonl_records,
)
from scripts.stone3d_miner import (
    CAPABILITY_3D_PATTERNS,
    _load_repos_jsonl,
    _resolve_gh_token,
    _save_jsonl_records,
    _save_repos_jsonl,
    classify_3d_text,
    fetch_repo_meta,
)

DEFAULT_STONES_DIR = Path("data/stones")
_CONV_SCOPE_RE = re.compile(r"^(fix|feat|perf|refactor|sec|security|docs|test|build)(?:\(([^)]+)\))?!?:\s*", re.I)
_NOISE_RE = re.compile(
    r"^(merge pull request|merge branch|merge remote|chore\(release\)|release\b|bump\b|version\b|"
    r"docs?\b.*typo|style\b|lint\b|fmt\b|format\b|ci\b.*cache|update changelog|revert\b)",
    re.I,
)
_GENERIC_DEPTH_RE = re.compile(
    r"\b(bug|crash|deadlock|race|leak|oom|overflow|underflow|nan|inf|timeout|retry|backoff|"
    r"fallback|cache|batch|vectoriz|parallel|simd|gpu|cuda|vulkan|shader|collision|penetrat|"
    r"normal|tangent|uv|bake|determinist|regression|benchmark|precision|accuracy|tolerance|"
    r"edge.?case|invariant|atomic|idempoten|schema|protocol|compat|migration|robust|stabil)\b",
    re.I,
)


def slugify_name(raw: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", (raw or "").strip().lower()).strip("_-")
    return s[:48] or "corpus"


def list_local_corpora(data_dir: Path | None = None) -> dict[str, Path]:
    """Return `{corpus_name: commits_jsonl_path}` for legacy + `data/stones/*/` corpora."""
    base = data_dir if data_dir is not None else (_REPO_ROOT / "data")
    out: dict[str, Path] = {}
    legacy = {
        "harness": base / "harness_commits" / "commits.jsonl",
        "3d": base / "3d_stone" / "commits.jsonl",
    }
    for name, path in legacy.items():
        if path.is_file():
            out[name] = path
    stones_dir = base / "stones"
    if stones_dir.is_dir():
        for child in sorted(stones_dir.iterdir()):
            cand = child / "commits.jsonl"
            if child.is_dir() and cand.is_file():
                out[child.name] = cand
    return out


def classify_generic(subject: str, body: str = "") -> tuple[str, ...]:
    """Extract clean lightweight tags from conventional scopes and technical keywords."""
    tags: list[str] = []
    m = _CONV_SCOPE_RE.match((subject or "").strip())
    if m:
        kind = m.group(1).lower()
        scope = (m.group(2) or "").strip().lower()
        tags.append(kind)
        if scope:
            for part in re.split(r"[/,\s]+", scope):
                p = slugify_name(part)
                if p and len(p) <= 24 and p not in tags:
                    tags.append(p)
    hay = f"{subject}\n{body}"
    for hit in sorted({x.group(0).lower() for x in _GENERIC_DEPTH_RE.finditer(hay)})[:3]:
        if hit not in tags:
            tags.append(hit)
    return tuple(tags[:6])


def classify_for_preset(subject: str, body: str, preset: str) -> tuple[str, ...]:
    p = (preset or "generic").strip().lower()
    if p == "harness":
        return classify_commit_text(f"{subject}\n{body}")
    if p == "3d":
        return classify_3d_text(f"{subject}\n{body}")
    return classify_generic(subject, body)


def score_generic_commit(rec: CommitRecord) -> tuple[float, list[str]]:
    subj = (rec.subject or "").strip()
    body = (rec.body_snippet or "").strip()
    hay = f"{subj}\n{body}"
    score = 20.0
    tags: list[str] = []

    if _NOISE_RE.search(subj):
        score -= 35.0
        tags.append("noise")

    m = _CONV_SCOPE_RE.match(subj)
    if m:
        kind = m.group(1).lower()
        score += {"perf": 15.0, "sec": 16.0, "security": 16.0, "fix": 14.0, "feat": 12.0, "refactor": 10.0}.get(kind, 6.0)
        tags.append(kind)

    depth_hits = {x.group(0).lower() for x in _GENERIC_DEPTH_RE.finditer(hay)}
    if depth_hits:
        score += min(30.0, len(depth_hits) * 7.5)
        tags.extend(sorted(depth_hits)[:3])

    if len(body) >= 40:
        score += 10.0
        tags.append("explained")
    elif len(body) >= 15:
        score += 4.0

    if rec.buckets:
        score += min(12.0, len(rec.buckets) * 3.0)

    if rec.date >= "2026-01-01":
        score += 5.0
    elif rec.date >= "2025-01-01":
        score += 3.0

    return round(score, 1), tags


def fetch_topic_commits(
    repo: str,
    *,
    preset: str = "generic",
    max_pages: int = 2,
    per_page: int = 100,
    keyword_filter: re.Pattern[str] | None = None,
    token: str = "",
    sleep_sec: float = 0.12,
) -> tuple[list[CommitRecord], dict[str, Any]]:
    records: list[CommitRecord] = []
    meta = {"repo": repo, "pages": 0, "raw": 0, "matched": 0, "error": "", "rate_remaining": None}
    per = max(1, min(100, int(per_page)))
    for page in range(1, max(1, int(max_pages)) + 1):
        url = f"https://api.github.com/repos/{repo}/commits?{urllib.parse.urlencode({'per_page': per, 'page': page})}"
        try:
            data, hdrs = github_get_json(url, token=token, timeout=20.0)
        except urllib.error.HTTPError as exc:
            meta["error"] = f"HTTP {exc.code}"
            break
        except Exception as exc:
            meta["error"] = str(exc)
            break
        meta["pages"] += 1
        rem = hdrs.get("x-ratelimit-remaining")
        if rem is not None and str(rem).isdigit():
            meta["rate_remaining"] = int(rem)
        if not isinstance(data, list) or not data:
            break
        meta["raw"] += len(data)
        for item in data:
            if not isinstance(item, dict):
                continue
            sha = str(item.get("sha") or "")[:12]
            cobj = item.get("commit") or {}
            msg = str(cobj.get("message") or "").strip()
            lines = msg.splitlines()
            subject = lines[0].strip() if lines else ""
            body = "\n".join(lines[1:]).strip()
            if _NOISE_RE.search(subject):
                continue
            if keyword_filter is not None and not keyword_filter.search(f"{subject}\n{body}"):
                continue
            buckets = classify_for_preset(subject, body, preset)
            if preset in ("harness", "3d") and not buckets:
                continue
            author_obj = cobj.get("author") or {}
            date = str(author_obj.get("date") or "")[:10]
            author = str(author_obj.get("name") or "")[:40]
            html_url = str(item.get("html_url") or f"https://github.com/{repo}/commit/{sha}")
            records.append(
                CommitRecord(
                    repo=repo,
                    sha=sha,
                    date=date,
                    author=author,
                    subject=subject[:180],
                    body_snippet=re.sub(r"\s+", " ", body)[:280],
                    url=html_url,
                    buckets=buckets,
                    source=f"sail:{preset}",
                )
            )
        if len(data) < per:
            break
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    meta["matched"] = len(records)
    return records, meta


def distill_sail_stone(
    name: str,
    records: list[CommitRecord],
    repos_meta: dict[str, dict[str, Any]],
    *,
    preset: str = "generic",
    top_overall: int = 25,
    top_per_tag: int = 5,
) -> tuple[str, dict[str, Any]]:
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    repo_counts = Counter(r.repo for r in records)
    tag_counts = Counter(b for r in records for b in r.buckets)

    scored: list[tuple[float, list[str], CommitRecord]] = []
    for r in records:
        sc, tags = score_generic_commit(r)
        if "noise" in tags:
            continue
        scored.append((sc, tags, r))
    scored.sort(key=lambda it: (it[0], it[2].date, it[2].sha), reverse=True)

    summary = {
        "name": name,
        "preset": preset,
        "generated_at": now,
        "total_commits": len(records),
        "total_repos": len(repo_counts),
        "cataloged_repos": len(repos_meta),
        "top_tags": dict(tag_counts.most_common(25)),
        "top_repos": repo_counts.most_common(25),
    }

    lines = [
        f"# Philosopher's Stone — `{name}` (preset: `{preset}`)",
        "",
        f"- Generated: `{now}`",
        f"- Corpus: **{len(records)}** commits across **{len(repo_counts)}** repos (**{len(repos_meta)}** cataloged)",
        "",
    ]
    top_cat = sorted(repos_meta.values(), key=lambda x: int(x.get("stars") or 0), reverse=True)[:25]
    if top_cat:
        lines.extend([
            "## Top Cataloged Repos",
            "",
            "| Repo | Stars | Lang | License | Focus |",
            "|---|---:|---|---|---|",
        ])
        for rm in top_cat:
            desc = str(rm.get("description") or "").replace("|", "\\|")[:80]
            lines.append(f"| `{rm['repo']}` | {rm.get('stars', 0):,} | {rm.get('language') or '-'} | {rm.get('license') or '-'} | {desc} |")
        lines.append("")

    lines.extend([
        f"## Top {min(top_overall, len(scored))} Highest-Signal Commits",
        "",
        "| # | Score | Repo | Date | Commit | Tags | SHA |",
        "|---:|---:|---|---|---|---|---|",
    ])
    for idx, (sc, _tags, rec) in enumerate(scored[:top_overall], 1):
        subj = rec.subject.replace("|", "\\|")[:92]
        t_str = ", ".join(rec.buckets[:3]) or "-"
        lines.append(f"| {idx} | **{sc:.1f}** | `{rec.repo}` | {rec.date} | {subj} | `{t_str}` | `{rec.sha}` |")
    lines.append("")

    # Per-tag highlights (cross-repo diverse)
    if preset == "harness":
        tag_order = [n for n, _ in HARNESS_PATTERNS]
    elif preset == "3d":
        tag_order = [n for n, _ in CAPABILITY_3D_PATTERNS]
    else:
        tag_order = [t for t, _c in tag_counts.most_common(12)]

    if tag_order:
        lines.extend(["## Highlights by Tag", ""])
        for tag in tag_order:
            picked: list[tuple[float, CommitRecord]] = []
            seen_r: Counter[str] = Counter()
            for sc, _tags, rec in scored:
                if tag not in rec.buckets or seen_r[rec.repo] >= 2:
                    continue
                picked.append((sc, rec))
                seen_r[rec.repo] += 1
                if len(picked) >= top_per_tag:
                    break
            if not picked:
                continue
            lines.append(f"### `{tag}`")
            for sc, rec in picked:
                lines.append(f"- **`{sc:.1f}`** `{rec.repo}` ({rec.date}) — {rec.subject} (`{rec.sha}`)")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n", summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="General GitHub miner & Philosopher's Stone distiller.")
    p.add_argument("query", nargs="?", default="", help="GitHub discovery query for any topic.")
    p.add_argument("--name", default="", help="Corpus slug stored under data/stones/<name>/.")
    p.add_argument("--preset", choices=("generic", "harness", "3d"), default="generic")
    p.add_argument("--repo", action="append", default=[], help="Explicit owner/name repo (repeatable).")
    p.add_argument("--filter", dest="kw_filter", default="", help="Optional regex filter on commit message.")
    p.add_argument("--max-repos", type=int, default=20)
    p.add_argument("--max-pages", type=int, default=2)
    p.add_argument("--list", action="store_true", help="List all local corpora.")
    p.add_argument("--offline-distill", default="", help="Re-distill an existing local corpus by name.")
    p.add_argument("--stones-dir", type=Path, default=DEFAULT_STONES_DIR)
    args = p.parse_args(argv)

    if args.list:
        corpora = list_local_corpora()
        if not corpora:
            print("No local corpora found.")
            return 0
        for cname, cpath in sorted(corpora.items()):
            cnt = sum(1 for ln in cpath.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
            print(f"  {cname:<18} {cnt:6d} commits  ({cpath})")
        return 0

    if args.offline_distill:
        slug = slugify_name(args.offline_distill)
        out_dir = args.stones_dir / slug
        commits_p = out_dir / "commits.jsonl"
        if not commits_p.is_file():
            print(f"[sail] error: corpus '{slug}' not found at {commits_p}", file=sys.stderr)
            return 1
        recs = load_jsonl_records(commits_p)
        rmeta = _load_repos_jsonl(out_dir / "repos.jsonl")
        md, summary = distill_sail_stone(slug, recs, rmeta, preset=args.preset)
        (out_dir / "stone.md").write_text(md, encoding="utf-8")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[sail] re-distilled '{slug}' ({len(recs)} commits) -> {out_dir / 'stone.md'}")
        return 0

    if not args.query.strip() and not args.repo:
        p.error("provide a search query, at least one --repo, --list, or --offline-distill")

    slug = slugify_name(args.name or args.query or (args.repo[0].split("/")[-1] if args.repo else "corpus"))
    out_dir = args.stones_dir / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    commits_p = out_dir / "commits.jsonl"
    repos_p = out_dir / "repos.jsonl"

    token = _resolve_gh_token()
    pool: list[str] = []
    for r in args.repo:
        clean = r.strip().strip("/")
        if "/" in clean and clean not in pool:
            pool.append(clean)
    if args.query.strip():
        found = discover_harness_repos(args.query.strip(), max_repos=max(1, args.max_repos), token=token)
        for r in found:
            if r not in pool and len(pool) < args.max_repos:
                pool.append(r)

    kw_re = re.compile(args.kw_filter, re.I) if args.kw_filter.strip() else None
    existing = load_jsonl_records(commits_p) if commits_p.is_file() else []
    dedup = {f"{r.repo}@{r.sha}": r for r in existing}
    repos_meta = _load_repos_jsonl(repos_p)

    print(f"[sail:{slug}] preset={args.preset} repos={len(pool)} (existing={len(existing)} commits)")
    for idx, repo in enumerate(pool, 1):
        rm = fetch_repo_meta(repo, token=token)
        if rm:
            repos_meta[rm["repo"]] = rm
        new_recs, meta = fetch_topic_commits(
            repo,
            preset=args.preset,
            max_pages=args.max_pages,
            keyword_filter=kw_re,
            token=token,
        )
        for nr in new_recs:
            dedup[f"{nr.repo}@{nr.sha}"] = nr
        err_bit = f" err={meta['error']}" if meta["error"] else ""
        print(f"[{idx:2d}/{len(pool)}] {repo:<36} raw={meta['raw']:3d} match={meta['matched']:3d} rem={meta['rate_remaining']}{err_bit}", flush=True)
        if idx % 10 == 0:
            _save_jsonl_records(list(dedup.values()), commits_p)
            _save_repos_jsonl(repos_meta, repos_p)
        if meta.get("rate_remaining") is not None and meta["rate_remaining"] < 50:
            print("[sail] stopping early to preserve GitHub rate limit", file=sys.stderr)
            break

    final_recs = list(dedup.values())
    _save_jsonl_records(final_recs, commits_p)
    _save_repos_jsonl(repos_meta, repos_p)
    md, summary = distill_sail_stone(slug, final_recs, repos_meta, preset=args.preset)
    (out_dir / "stone.md").write_text(md, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[sail:{slug}] DONE: {len(final_recs)} commits across {len(repos_meta)} repos -> {out_dir / 'stone.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
