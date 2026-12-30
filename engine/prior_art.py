"""Offline-first Prior-Art & Philosopher's Stone research tool (`prior_art` / `/prior-art`).

Default mode (`offline`, $0, zero network):
  Queries the local mined GitHub harness corpus (`data/harness_commits/commits.jsonl` +
  persistent user upvotes in `votes.json`) using `scripts.harness_ranker.rank_commits`.

Opt-in online modes (`online`, `so`, `gh`):
  Strictly gated behind `online_mode in ("hybrid", "online")` and routed through
  `engine.remote.open_remote_request` so `require_vpn` (Mullvad / Tor SOCKS5h) fails closed.
  Responses are lightly cached under `data/harness_commits/prior_art_cache.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from core.state import DATA_DIR
from engine.remote import normalize_online_mode, normalize_require_vpn, open_remote_request
from scripts.harness_miner import load_jsonl_records
from scripts.harness_ranker import load_votes, rank_commits

DEFAULT_CORPUS_DIR = DATA_DIR / "harness_commits"
DEFAULT_COMMITS_PATH = DEFAULT_CORPUS_DIR / "commits.jsonl"
DEFAULT_VOTES_PATH = DEFAULT_CORPUS_DIR / "votes.json"
DEFAULT_3D_CORPUS_DIR = DATA_DIR / "3d_stone"
DEFAULT_3D_COMMITS_PATH = DEFAULT_3D_CORPUS_DIR / "commits.jsonl"
DEFAULT_CACHE_PATH = DEFAULT_CORPUS_DIR / "prior_art_cache.json"
_CACHE_TTL_SEC = 24 * 3600
_VALID_MODES = frozenset({"offline", "online", "so", "gh"})
_MODE_ALIASES = {
    "local": "offline",
    "stone": "offline",
    "corpus": "offline",
    "both": "online",
    "all": "online",
    "web": "online",
    "stackoverflow": "so",
    "stack": "so",
    "stackexchange": "so",
    "github": "gh",
    "repos": "gh",
}


def parse_prior_art_arg(raw_arg: str) -> dict[str, Any]:
    """Parse `<query> [| offline|online|so|gh] [| bucket:<name>] [| repo:<name>] [| limit:<N>]`."""
    raw = (raw_arg or "").strip()
    query_parts: list[str] = []
    mode = "offline"
    bucket = ""
    repo = ""
    limit = 8
    only_voted = False
    corpus = "harness"

    for chunk in raw.split("|"):
        seg = chunk.strip()
        if not seg:
            continue
        low = seg.lower()
        if low in ("3d", "stone:3d", "corpus:3d"):
            corpus = "3d"
            continue
        if low in ("harness", "stone:harness", "corpus:harness"):
            corpus = "harness"
            continue
        if low in ("all_corpora", "corpus:all", "stone:all"):
            corpus = "all"
            continue
        if low.startswith("corpus:") or low.startswith("stone:"):
            corpus = low.split(":", 1)[1].strip() or "harness"
            continue
        if low in _VALID_MODES:
            mode = low
            continue
        if low in _MODE_ALIASES:
            mode = _MODE_ALIASES[low]
            continue
        if low in ("voted", "upvoted", "hall"):
            only_voted = True
            continue
        if low.startswith("mode:"):
            cand = low.split(":", 1)[1].strip()
            mode = _MODE_ALIASES.get(cand, cand if cand in _VALID_MODES else mode)
            continue
        if low.startswith("bucket:"):
            bucket = seg.split(":", 1)[1].strip()
            continue
        if low.startswith("repo:"):
            repo = seg.split(":", 1)[1].strip()
            continue
        if low.startswith("limit:"):
            val_s = seg.split(":", 1)[1].strip()
            if val_s.isdigit():
                limit = max(1, min(25, int(val_s)))
            continue
        query_parts.append(seg)

    return {
        "query": " ".join(query_parts).strip(),
        "mode": mode,
        "bucket": bucket,
        "repo": repo,
        "limit": limit,
        "only_voted": only_voted,
        "corpus": corpus,
    }


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache: dict[str, Any], cache_path: Path) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Bound cache size so it stays crisp on disk
        if len(cache) > 120:
            items = sorted(
                cache.items(),
                key=lambda kv: float((kv[1] or {}).get("ts") or 0.0),
                reverse=True,
            )[:100]
            cache = dict(items)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(cache_path)
    except OSError:
        pass


def _read_http_json(url: str, *, require_vpn: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "User-Agent": "prometheus-prior-art/1.0",
        },
        method="GET",
    )
    with open_remote_request(req, timeout=timeout, require_vpn=require_vpn) as resp:
        raw = resp.read(2 * 1024 * 1024)
        enc = str(resp.headers.get("Content-Encoding") or "").lower()
    if "gzip" in enc or (len(raw) >= 2 and raw[:2] == b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return data if isinstance(data, dict) else {}


def _search_stackoverflow(query: str, *, limit: int, require_vpn: str) -> list[str]:
    q = urllib.parse.urlencode(
        {
            "order": "desc",
            "sort": "votes",
            "site": "stackoverflow",
            "pagesize": str(max(1, min(10, limit))),
            "q": query,
        }
    )
    url = f"https://api.stackexchange.com/2.3/search/advanced?{q}"
    data = _read_http_json(url, require_vpn=require_vpn)
    out: list[str] = []
    for item in (data.get("items") or [])[:limit]:
        if not isinstance(item, dict):
            continue
        score = int(item.get("score") or 0)
        ans = int(item.get("answer_count") or 0)
        acc = "✓" if item.get("is_answered") else "·"
        title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
        link = str(item.get("link") or "").strip()
        out.append(f"  [SO {score:+d} | {acc} {ans}a] {title}\n    {link}")
    return out


def _search_github_repos(query: str, *, limit: int, require_vpn: str) -> list[str]:
    q = urllib.parse.urlencode(
        {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": str(max(1, min(10, limit))),
        }
    )
    url = f"https://api.github.com/search/repositories?{q}"
    data = _read_http_json(url, require_vpn=require_vpn)
    out: list[str] = []
    for item in (data.get("items") or [])[:limit]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("full_name") or "").strip()
        stars = int(item.get("stargazers_count") or 0)
        desc = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:100]
        url_h = str(item.get("html_url") or "").strip()
        out.append(f"  [GH ★{stars}] {name} — {desc}\n    {url_h}")
    return out


def _format_offline_results(
    *,
    query: str,
    bucket: str,
    repo: str,
    limit: int,
    only_voted: bool,
    commits_path: Path,
    votes_path: Path,
    label: str = "offline $0",
) -> tuple[str, int]:
    if not commits_path.is_file():
        return (
            f"[prior_art] local corpus not found at {commits_path}.\n"
            "  Run `python3 scripts/harness_miner.py --fleet-100` to build it, "
            "or pass `| online` when online mode is enabled.",
            0,
        )
    records = load_jsonl_records(commits_path)
    votes = load_votes(votes_path)
    ranked = rank_commits(
        records,
        bucket=bucket,
        repo=repo,
        query=query,
        limit=limit,
        hide_noise=True,
        only_voted=only_voted,
        votes=votes,
    )
    scope_bits = [f"corpus={len(records)} commits"]
    if bucket:
        scope_bits.append(f"bucket={bucket}")
    if repo:
        scope_bits.append(f"repo={repo}")
    if query:
        scope_bits.append(f"q={query!r}")
    if only_voted:
        scope_bits.append("only_voted=true")
    header = f"[prior_art | {label}] ({', '.join(scope_bits)})"
    if not ranked:
        return header + "\n  (no matching local commits found)", 0
    lines = [header]
    for idx, (sc, tags, rec) in enumerate(ranked, 1):
        bk = ",".join(rec.buckets[:3]) or "-"
        t_clean = ",".join(t for t in tags if t != "noise")[:36]
        lines.append(f"  {idx:2d}. [{sc:5.1f}] {rec.repo} ({rec.date}) {rec.sha} | {rec.subject}")
        note = str((votes.get(rec.sha) or {}).get("note") or "").strip()
        meta = f"      buckets={bk}" + (f"  tags={t_clean}" if t_clean else "")
        if note:
            meta += f"  note={note[:80]}"
        lines.append(meta)
    return "\n".join(lines), len(ranked)


def _resolve_local_corpora(corpus: str, *, commits_path: Path | None = None) -> list[tuple[str, Path]]:
    """Resolve `corpus` (`harness`, `3d`, `<slug>`, or `all`) to `[(name, jsonl_path), ...]`."""
    if commits_path is not None:
        return [(corpus or "custom", commits_path)]
    try:
        from scripts.sail import list_local_corpora

        avail = list_local_corpora()
    except Exception:
        avail = {}
    if not avail:
        if DEFAULT_COMMITS_PATH.is_file():
            avail["harness"] = DEFAULT_COMMITS_PATH
        if DEFAULT_3D_COMMITS_PATH.is_file():
            avail["3d"] = DEFAULT_3D_COMMITS_PATH

    c_low = (corpus or "harness").strip().lower()
    if c_low == "all":
        return sorted(avail.items())
    if c_low in avail:
        return [(c_low, avail[c_low])]
    if c_low == "3d":
        return [("3d", DEFAULT_3D_COMMITS_PATH)]
    if c_low == "harness":
        return [("harness", DEFAULT_COMMITS_PATH)]
    return [(c_low, DATA_DIR / "stones" / c_low / "commits.jsonl")]


def native_prior_art(
    arg: str,
    *,
    cwd: str | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
    commits_path: Path | None = None,
    votes_path: Path | None = None,
    cache_path: Path | None = None,
) -> str:
    """Search local Philosopher's Stone corpora offline ($0) plus optional VPN-guarded SO/GitHub."""
    _ = cwd
    raw_clean = (arg or "").strip().lower()
    if raw_clean in ("list", "corpora", "stones"):
        pairs = _resolve_local_corpora("all", commits_path=commits_path)
        if not pairs:
            return "[prior_art] no local corpora found yet. Run `python3 scripts/sail.py \"<topic>\"` to build one."
        out_l = ["[prior_art | local corpora ($0 offline)]"]
        for cname, cp in pairs:
            cnt = sum(1 for ln in cp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()) if cp.is_file() else 0
            out_l.append(f"  - {cname:<16} {cnt:6d} commits  ({cp})")
        out_l.append("  Query with: /prior-art <query> | corpus:<name|all>")
        return "\n".join(out_l)

    parsed = parse_prior_art_arg(arg)
    query: str = parsed["query"]
    mode: str = parsed["mode"]
    bucket: str = parsed["bucket"]
    repo: str = parsed["repo"]
    limit: int = parsed["limit"]
    only_voted: bool = parsed["only_voted"]
    corpus: str = parsed.get("corpus", "harness")

    v_path = votes_path if votes_path is not None else DEFAULT_VOTES_PATH
    k_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH

    eff_online = normalize_online_mode(online_mode if online_mode is not None else os.environ.get("GIN_ONLINE_MODE", "offline"))
    eff_vpn = normalize_require_vpn(require_vpn if require_vpn is not None else os.environ.get("GIN_REQUIRE_VPN", "mullvad"))

    sections: list[str] = []
    if mode in ("offline", "online"):
        targets = _resolve_local_corpora(corpus, commits_path=commits_path)
        if not targets:
            sections.append(f"[prior_art] no local corpus found matching '{corpus}'")
        elif len(targets) == 1:
            t_name, t_path = targets[0]
            label = f"offline {t_name} $0" if t_name != "harness" else "offline $0"
            off_txt, _off_cnt = _format_offline_results(
                query=query,
                bucket=bucket,
                repo=repo,
                limit=limit,
                only_voted=only_voted,
                commits_path=t_path,
                votes_path=v_path,
                label=label,
            )
            sections.append(off_txt)
        else:
            all_recs = []
            for _t_name, t_path in targets:
                if t_path.is_file():
                    all_recs.extend(load_jsonl_records(t_path))
            votes = load_votes(v_path)
            ranked = rank_commits(
                all_recs,
                bucket=bucket,
                repo=repo,
                query=query,
                limit=limit,
                hide_noise=True,
                only_voted=only_voted,
                votes=votes,
            )
            names_lbl = ",".join(n for n, _ in targets)
            lines = [f"[prior_art | offline ALL ({names_lbl}) $0] (corpus={len(all_recs)} commits, q={query!r})"]
            if not ranked:
                lines.append("  (no matching local commits found)")
            else:
                for idx, (sc, tags, rec) in enumerate(ranked, 1):
                    bk = ",".join(rec.buckets[:3]) or "-"
                    lines.append(f"  {idx:2d}. [{sc:5.1f}] {rec.repo} ({rec.date}) {rec.sha} | {rec.subject}")
                    lines.append(f"      buckets={bk}  tags={','.join(t for t in tags if t != 'noise')[:36]}")
            sections.append("\n".join(lines))

    if mode in ("online", "so", "gh"):
        if eff_online not in ("hybrid", "online"):
            sections.append(
                f"[prior_art | {mode}] blocked: online_mode={eff_online} "
                "(enable `/online auto` or `/online online` with VPN guard first; offline corpus search stays $0)"
            )
            return "\n\n".join(sections)
        if not query:
            sections.append(f"[prior_art | {mode}] error: provide a search query for live GitHub/Stack Overflow lookup")
            return "\n\n".join(sections)

        cache = _load_cache(k_path)
        cache_key = hashlib.sha256(f"{mode}|{limit}|{query.lower()}".encode("utf-8")).hexdigest()[:24]
        cached = cache.get(cache_key)
        now = time.time()
        if isinstance(cached, dict) and (now - float(cached.get("ts") or 0.0)) < _CACHE_TTL_SEC:
            txt_c = str(cached.get("text") or "").strip()
            if txt_c:
                sections.append(txt_c + "\n  (cached)")
                return "\n\n".join(sections)

        live_lines: list[str] = [f"[prior_art | live {mode} via vpn={eff_vpn}] q={query!r}"]
        any_ok = False
        if mode in ("online", "so"):
            try:
                so_rows = _search_stackoverflow(query, limit=min(limit, 6), require_vpn=eff_vpn)
                any_ok = True
                if so_rows:
                    live_lines.append("  -- Stack Overflow --")
                    live_lines.extend(so_rows)
                else:
                    live_lines.append("  -- Stack Overflow -- (no hits)")
            except Exception as exc:
                live_lines.append(f"  -- Stack Overflow error: {exc}")
        if mode in ("online", "gh"):
            try:
                gh_rows = _search_github_repos(query, limit=min(limit, 6), require_vpn=eff_vpn)
                any_ok = True
                if gh_rows:
                    live_lines.append("  -- GitHub Repos --")
                    live_lines.extend(gh_rows)
                else:
                    live_lines.append("  -- GitHub Repos -- (no hits)")
            except Exception as exc:
                live_lines.append(f"  -- GitHub error: {exc}")

        live_txt = "\n".join(live_lines)
        if any_ok:
            cache[cache_key] = {"ts": now, "text": live_txt, "query": query, "mode": mode}
            _save_cache(cache, k_path)
        sections.append(live_txt)

    return "\n\n".join(sections)


def dispatch_native_prior_art(
    line: str,
    *,
    cwd: str | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str | None:
    """Dispatch `[tool] prior_art <arg>` (or alias `philosopher_stone` / `stone`)."""
    stripped = (line or "").strip()
    for prefix in ("[tool] prior_art", "[tool] philosopher_stone", "[tool] stone"):
        if stripped == prefix:
            return native_prior_art("", cwd=cwd, online_mode=online_mode, require_vpn=require_vpn)
        if stripped.startswith(prefix + " "):
            arg = stripped[len(prefix) :].strip()
            return native_prior_art(arg, cwd=cwd, online_mode=online_mode, require_vpn=require_vpn)
    return None
