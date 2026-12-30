#!/usr/bin/env python3
"""3D Character Pipeline Philosopher's Stone Miner & Distiller.

Reuses `scripts/harness_miner.py` HTTP/JSONL helpers to mine top open-source
3D character, hair-strand, collision/physics, PBR texturing, rigging/skinning,
reference-matching, and glTF/Blender pipeline repos on GitHub.

Outputs under `data/3d_stone/`:
  - `repos.jsonl`             — repo metadata (stars, language, license, description, topics)
  - `commits.jsonl`           — deduplicated 3D-relevant commits tagged by capability bucket
  - `summary.json`            — bucket counts, repo counts, top gems
  - `philosopher_stone_3d.md` — distilled architecture & commit playbook (for Prometheus & humans)

Examples:
  python3 scripts/stone3d_miner.py --fleet-3d --max-pages 3
  python3 scripts/stone3d_miner.py --offline-report
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as _dt
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.harness_miner import CommitRecord, discover_harness_repos, github_get_json, load_jsonl_records

DEFAULT_3D_OUT_DIR = Path("data/3d_stone")

SEED_3D_REPOS: tuple[str, ...] = (
    # Hair & grooming
    "hyz317/HairDeck",
    "YuliangXiu/ECON",
    "yuzu-vision/HairStep",
    "eth-ait/NeuralHaircut",
    "ShenhanQian/GaussianAvatars",
    "vrm-c/vrm-specification",
    # Modular human / rig / MPFB / SMPL
    "makehumancommunity/mpfb2",
    "makehumancommunity/makehuman",
    "vchoutas/smplx",
    "naver/anny",
    "KhronosGroup/glTF-Blender-IO",
    "mikedh/trimesh",
    "isl-org/Open3D",
    # Image-to-3D / reference matching / PBR paint
    "Tencent/Hunyuan3D-2",
    "Tencent-Hunyuan/Hunyuan3D-2.1",
    "microsoft/TRELLIS",
    "VAST-AI-Research/TripoSR",
    "VAST-AI-Research/TripoSG",
    "Stability-AI/stable-fast-3d",
    "TencentARC/InstantMesh",
    "Wukailu/Unique3D",
    "SUDO-AI-3D/zero123plus",
    "dreamgaussian/dreamgaussian",
    # Physics / collision / cloth / hair sim
    "NVIDIA/Warp",
    "taichi-dev/taichi",
    "google-deepmind/mujoco",
    "pmndrs/three-stdlib",
)

FLEET_3D_QUERIES: tuple[str, ...] = (
    "hair cards OR hair strand 3d",
    "blender hair addon OR grooming",
    "3d character rigging skinning python",
    "pbr texture baking multiview 3d",
    "image to 3d mesh glb",
    "cloth collision xpbd OR verlet",
    "makehuman OR mpfb blender",
    "3d human reconstruction reference",
    "gltf modular avatar OR layered clothing",
    "neural hair OR strand reconstruction",
)

CAPABILITY_3D_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hair_strands", re.compile(r"\b(hair|strand|scalp|hairline|bangs|fringe|groom|clump|braid|hair.?card|hair.?curl|curls|curly|ponytail|wavy|follicle|hairdeck|hairstep|marschner|kajiya|gbh|tress)\b", re.I)),
    ("collision_physics", re.compile(r"\b(collis|penetrat|self.?intersect|sdf|signed.?distance|cloth|verlet|xpbd|spring.?bone|capsule|ellipsoid|drape|gravity|contact.?solver|clipping|barrier|depenetr)\b", re.I)),
    ("textures_pbr", re.compile(r"\b(pbr|albedo|base.?color|normal.?map|roughness|metallic|ao\b|ambient.?occlu|bake|baking|uv\b|uvs|unwrap|seam|inpaint|delight|de.?light|multi.?view.?paint|texture|texel|mipmap|padding|dilat|bleed)\b", re.I)),
    ("rigging_skinning", re.compile(r"\b(rig|rigging|armature|bone|skeleton|skinning|skin.?weight|weight.?paint|lbs\b|dual.?quat|mpfb|makehuman|mixamo|smpl|retarget|pose|t.?pose|a.?pose|blendshape|morph|shape.?key)\b", re.I)),
    ("face_eyes_mouth", re.compile(r"\b(face|facial|eye|iris|cornea|sclera|socket|eyelash|eyebrow|brow|lip|mouth|teeth|tongue|jaw|ear|nose|forehead|cheek|facs|expression|head|neck)\b", re.I)),
    ("layered_garments", re.compile(r"\b(garment|outfit|layer|layered|modular|attach|socket|slot|wearable|accessor|armor|cape|hide.?under|mask.?body|occlu|shrinkwrap|offset)\b", re.I)),
    ("mesh_geometry", re.compile(r"\b(manifold|watertight|remesh|retopo|quad|decimat|lod\b|smooth|laplacian|crease|graft|stitch|boolean|winding|flip.?normal|tangent|bishop|trimesh|bmesh|subdiv|bevel)\b", re.I)),
    ("reference_matching", re.compile(r"\b(reference|image.?to.?3d|img2?3d|single.?view|multi.?view|silhouette|proportion|landmark|depth.?map|controlnet|canonical|reconstruction|tripo|hunyuan|trellis)\b", re.I)),
    ("shaders_rendering", re.compile(r"\b(shader|cycles|eevee|principled|bsdf|sss\b|subsurface|specular|anisotrop|sheen|coat|ior\b|hdri|lighting|studio|denois|turnaround|material|gloss|fresnel|bsdf)\b", re.I)),
    ("automation_pipeline", re.compile(r"\b(headless|blender|bpy|pipeline|export|import|gltf|glb\b|fbx|obj\b|batch|cache|determinist|benchmark|eval|render.?test|regression)\b", re.I)),
)

SIGNAL_3D_RE = re.compile(
    r"\b(hair|strand|scalp|collis|cloth|verlet|xpbd|spring|sdf|pbr|albedo|roughness|normal|uv|bake|texture|"
    r"rig|bone|skin|weight|mpfb|smpl|pose|face|eye|lip|mouth|neck|garment|layer|modular|socket|"
    r"mesh|manifold|watertight|remesh|decimat|smooth|laplacian|graft|stitch|reference|multiview|"
    r"shader|cycles|eevee|sss|anisotrop|bsdf|gltf|glb|blender|bpy|trimesh)\b",
    re.I,
)

_NOISE_RE = re.compile(
    r"^(merge pull request|merge branch|merge remote|chore\(release\)|release\b|bump\b|version\b|"
    r"docs?\b.*typo|style\b|lint\b|fmt\b|format\b|ci\b.*cache|update changelog|revert\b)",
    re.I,
)
_CONV_HIGH_RE = re.compile(r"^(fix|feat|perf|refactor|sec)(\([^)]+\))?!?:", re.I)
_DEPTH_3D_RE = re.compile(
    r"\b(watertight|manifold|self.?intersect|penetrat|collis|sdf|xpbd|verlet|bishop|parallel.?transport|"
    r"anisotrop|marschner|kajiya|sss|subsurface|delight|seam|padding|dilat|inpaint|uv.?pack|"
    r"dual.?quat|weight|heat.?diffus|shrinkwrap|laplacian|taubin|crease|quad|decimat|lod|"
    r"silhouette|landmark|canonical|multi.?view|cross.?view|bake|normal.?map|tangent.?space|"
    r"determinist|regression|benchmark|memory|oom|cuda|vulkan|fp16|bf16)\b",
    re.I,
)


def _resolve_gh_token() -> str:
    try:
        proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=5.0)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def classify_3d_text(text: str) -> tuple[str, ...]:
    hay = text or ""
    return tuple(name for name, pat in CAPABILITY_3D_PATTERNS if pat.search(hay))


def score_3d_commit(rec: CommitRecord) -> tuple[float, list[str]]:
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
        score += {"perf": 14.0, "fix": 14.0, "feat": 12.0, "refactor": 10.0}.get(kind, 8.0)
        tags.append(kind)

    depth_hits = {m.group(0).lower() for m in _DEPTH_3D_RE.finditer(hay)}
    if depth_hits:
        score += min(32.0, len(depth_hits) * 8.0)
        tags.extend(sorted(depth_hits)[:3])

    if len(body) >= 40:
        score += 10.0
        tags.append("explained")
    elif len(body) >= 15:
        score += 4.0

    # Reward multi-bucket commits bridging hair/collision/texture/reference
    if rec.buckets:
        score += min(18.0, len(rec.buckets) * 5.0)

    if rec.date >= "2026-01-01":
        score += 5.0
    elif rec.date >= "2025-01-01":
        score += 3.0

    return round(score, 1), tags


def fetch_repo_meta(repo: str, *, token: str = "") -> dict[str, Any] | None:
    try:
        data, _ = github_get_json(f"https://api.github.com/repos/{repo}", token=token, timeout=15.0)
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("full_name"):
        return None
    lic = data.get("license") or {}
    return {
        "repo": str(data.get("full_name") or repo),
        "stars": int(data.get("stargazers_count") or 0),
        "forks": int(data.get("forks_count") or 0),
        "language": str(data.get("language") or ""),
        "license": str((lic.get("spdx_id") if isinstance(lic, dict) else "") or ""),
        "updated_at": str(data.get("pushed_at") or "")[:10],
        "description": re.sub(r"\s+", " ", str(data.get("description") or "")).strip()[:200],
        "topics": list(data.get("topics") or [])[:12],
        "url": str(data.get("html_url") or f"https://github.com/{repo}"),
    }


def fetch_3d_commits(
    repo: str,
    *,
    max_pages: int = 3,
    per_page: int = 100,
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
            hay = f"{subject}\n{body}"
            buckets = classify_3d_text(hay)
            if not buckets and not SIGNAL_3D_RE.search(hay):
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
                    source="github_3d",
                )
            )
        if len(data) < per:
            break
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    meta["matched"] = len(records)
    return records, meta


def _save_jsonl_records(records: list[CommitRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in records:
            k = f"{r.repo}@{r.sha}"
            if k in seen:
                continue
            seen.add(k)
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def _save_repos_jsonl(repos_meta: dict[str, dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for _k, val in sorted(repos_meta.items(), key=lambda kv: int((kv[1] or {}).get("stars") or 0), reverse=True):
            fh.write(json.dumps(val, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _load_repos_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict) and obj.get("repo"):
                out[str(obj["repo"])] = obj
        except Exception:
            continue
    return out


def distill_3d_stone(
    records: list[CommitRecord],
    repos_meta: dict[str, dict[str, Any]],
    *,
    top_per_bucket: int = 8,
    top_overall: int = 25,
) -> tuple[str, dict[str, Any]]:
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    repo_counts = Counter(r.repo for r in records)
    bucket_counts = Counter(b for r in records for b in r.buckets)
    total = max(1, len(records))

    scored: list[tuple[float, list[str], CommitRecord]] = []
    for r in records:
        sc, tags = score_3d_commit(r)
        if "noise" in tags:
            continue
        scored.append((sc, tags, r))
    scored.sort(key=lambda it: (it[0], it[2].date, it[2].sha), reverse=True)

    summary = {
        "generated_at": now,
        "total_commits": len(records),
        "total_repos_with_commits": len(repo_counts),
        "total_repos_cataloged": len(repos_meta),
        "bucket_counts": dict(bucket_counts.most_common()),
        "top_repos": repo_counts.most_common(30),
    }

    lines = [
        "# The 3D Character Philosopher's Stone — Distilled Pipeline Patterns",
        "",
        f"- Generated: `{now}`",
        f"- Corpus: **{len(records)}** deduplicated 3D-engineering commits across **{len(repo_counts)}** repositories (**{len(repos_meta)}** repos cataloged)",
        "",
        "## Capability Coverage Matrix",
        "",
        "| Bucket | Commits | Share |",
        "|---|---:|---:|",
    ]
    for bname, _ in CAPABILITY_3D_PATTERNS:
        c = bucket_counts.get(bname, 0)
        lines.append(f"| `{bname}` | {c} | {100.0 * c / total:.1f}% |")
    lines.append("")

    # Reference catalog of highest-star repos mined
    top_cat = sorted(repos_meta.values(), key=lambda x: int(x.get("stars") or 0), reverse=True)[:35]
    if top_cat:
        lines.append("## Top Cataloged 3D Open-Source Repos (Reference Models & Tools)")
        lines.append("")
        lines.append("| Repo | Stars | Lang | License | Focus |")
        lines.append("|---|---:|---|---|---|")
        for rm in top_cat:
            desc = str(rm.get("description") or "").replace("|", "\\|")[:80]
            lines.append(f"| `{rm['repo']}` | {rm.get('stars', 0):,} | {rm.get('language') or '-'} | {rm.get('license') or '-'} | {desc} |")
        lines.append("")

    # Overall highest-signal commits
    lines.append(f"## Top {min(top_overall, len(scored))} Highest-Signal 3D Commits Overall")
    lines.append("")
    lines.append("| # | Score | Repo | Date | Commit | Buckets | SHA |")
    lines.append("|---:|---:|---|---|---|---|---|")
    for idx, (sc, _tags, rec) in enumerate(scored[:top_overall], 1):
        subj = rec.subject.replace("|", "\\|")[:92]
        bk = ", ".join(rec.buckets[:3])
        lines.append(f"| {idx} | **{sc:.1f}** | `{rec.repo}` | {rec.date} | {subj} | `{bk}` | `{rec.sha}` |")
    lines.append("")

    # Per-bucket gems with cross-repo diversity (max 2 per repo per bucket!)
    lines.append("## Best Engineering Gems by 3D Capability Bucket")
    lines.append("")
    for bname, _ in CAPABILITY_3D_PATTERNS:
        picked: list[tuple[float, list[str], CommitRecord]] = []
        seen_repo: Counter[str] = Counter()
        for item in scored:
            if bname not in item[2].buckets:
                continue
            if seen_repo[item[2].repo] >= 2:
                continue
            picked.append(item)
            seen_repo[item[2].repo] += 1
            if len(picked) >= top_per_bucket:
                break
        if not picked:
            continue
        lines.append(f"### `{bname}`")
        for sc, tags, rec in picked:
            tag_txt = ", ".join(t for t in tags if t != "noise")[:44]
            lines.append(f"- **`{sc:.1f}`** `{rec.repo}` ({rec.date}) — {rec.subject} (`{rec.sha}`) *[{tag_txt}]*")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n", summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mine top open-source 3D character/hair/PBR/collision repos.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_3D_OUT_DIR)
    p.add_argument("--fleet-3d", action="store_true", help="Seed + auto-discover ~80-100 top 3D repos.")
    p.add_argument("--max-repos", type=int, default=90)
    p.add_argument("--max-pages", type=int, default=3)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--offline-report", action="store_true")
    args = p.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    commits_p = out_dir / "commits.jsonl"
    repos_p = out_dir / "repos.jsonl"
    stone_p = out_dir / "philosopher_stone_3d.md"
    sum_p = out_dir / "summary.json"

    records = load_jsonl_records(commits_p) if commits_p.is_file() else []
    repos_meta = _load_repos_jsonl(repos_p)

    if args.offline_report or not args.fleet_3d:
        # Re-classify offline with latest sharpened patterns so zero extra API calls are needed.
        retagged = [
            CommitRecord(
                repo=r.repo,
                sha=r.sha,
                date=r.date,
                author=r.author,
                subject=r.subject,
                body_snippet=r.body_snippet,
                url=r.url,
                buckets=classify_3d_text(f"{r.subject}\n{r.body_snippet}"),
                source=r.source,
            )
            for r in records
        ]
        _save_jsonl_records(retagged, commits_p)
        md, summary = distill_3d_stone(retagged, repos_meta)
        stone_p.write_text(md, encoding="utf-8")
        sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[stone3d] distilled {len(retagged)} commits across {len(repos_meta)} repos -> {stone_p}")
        return 0

    token = _resolve_gh_token()
    if not token:
        print("[stone3d] warning: no GitHub token found; rate limit will be 60/hr", file=sys.stderr)

    existing_repos = {r.repo for r in records}
    pool: list[str] = []
    for r in SEED_3D_REPOS:
        if r not in pool:
            pool.append(r)

    for q in FLEET_3D_QUERIES:
        if len(pool) >= args.max_repos:
            break
        try:
            found = discover_harness_repos(q, max_repos=12, token=token)
            for r in found:
                if r not in pool and len(pool) < args.max_repos:
                    pool.append(r)
        except Exception as exc:
            print(f"[stone3d] discover '{q}' failed: {exc}", file=sys.stderr)
        time.sleep(0.25)

    print(f"[stone3d] fleet size={len(pool)} (already have {len(existing_repos)} repos / {len(records)} commits)")
    dedup: dict[str, CommitRecord] = {f"{r.repo}@{r.sha}": r for r in records}
    fetched_cnt = 0
    for idx, repo in enumerate(pool, 1):
        if args.skip_existing and repo in existing_repos:
            continue
        rm = fetch_repo_meta(repo, token=token)
        if rm:
            repos_meta[rm["repo"]] = rm
        new_recs, meta = fetch_3d_commits(repo, max_pages=args.max_pages, token=token)
        for nr in new_recs:
            dedup[f"{nr.repo}@{nr.sha}"] = nr
        fetched_cnt += 1
        err_bit = f" err={meta['error']}" if meta["error"] else ""
        print(
            f"[{idx:2d}/{len(pool)}] {repo:<36} raw={meta['raw']:3d} match={meta['matched']:3d} "
            f"rem={meta['rate_remaining']}{err_bit}",
            flush=True,
        )
        if fetched_cnt % 10 == 0:
            _save_jsonl_records(list(dedup.values()), commits_p)
            _save_repos_jsonl(repos_meta, repos_p)
        if meta.get("rate_remaining") is not None and meta["rate_remaining"] < 50:
            print("[stone3d] stopping early to preserve GitHub rate limit", file=sys.stderr)
            break

    final_records = list(dedup.values())
    _save_jsonl_records(final_records, commits_p)
    _save_repos_jsonl(repos_meta, repos_p)
    md, summary = distill_3d_stone(final_records, repos_meta)
    stone_p.write_text(md, encoding="utf-8")
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[stone3d] DONE: {len(final_records)} unique commits across {len(repos_meta)} repos -> {stone_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
