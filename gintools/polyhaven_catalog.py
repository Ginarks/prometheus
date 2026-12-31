"""Live Free CC0 Photoreal PBR Database Client (`gintools/polyhaven_catalog.py`).

Queries **Poly Haven** (`https://api.polyhaven.com` — CC0 1.0, zero API key) and **ambientCG**
(`https://ambientcg.com/api/v2/full_json` — CC0 1.0, zero API key) to index **thousands** of
real photogrammetry PBR textures (`Albedo + Normal + Roughness`) and 3D scanned props/trees/rocks,
downloading & caching only what each scene needs into gitignored `assets/library/world_packs/polyhaven/`.

Usage:
    python3 -m gintools.polyhaven_catalog search textures "grass"
    python3 -m gintools.polyhaven_catalog search models "rock"
    python3 -m gintools.polyhaven_catalog fetch-texture leafy_grass --res 1k
    python3 -m gintools.polyhaven_catalog fetch-model mossy_rock_01 --res 1k
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_UA = {"User-Agent": "prometheus-gintools/1.0 (local CC0 3D asset fetcher)"}
POLYHAVEN_API = "https://api.polyhaven.com"
AMBIENTCG_API = "https://ambientcg.com/api/v2/full_json"
DEFAULT_PH_ROOT = Path(
    os.environ.get("GIN_POLYHAVEN_ROOT", "/home/ginarks/.gintools/assets/library/world_packs/polyhaven")
)


def _get_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, out_p: Path, timeout: int = 45) -> Path:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.is_file() and out_p.stat().st_size > 256:
        return out_p
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out_p.write_bytes(resp.read())
    return out_p


def search_polyhaven(kind: str, query: str = "", *, limit: int = 20) -> list[dict[str, Any]]:
    """Search Poly Haven CC0 `textures`, `models`, or `hdris` (cached index in memory/disk)."""
    t = kind.strip().lower()
    if t not in ("textures", "models", "hdris"):
        raise ValueError(f"Unsupported kind {kind!r}; expected textures|models|hdris")
    idx_cache = DEFAULT_PH_ROOT / f"_index_{t}.json"
    if idx_cache.is_file():
        data = json.loads(idx_cache.read_text(encoding="utf-8"))
    else:
        data = _get_json(f"{POLYHAVEN_API}/assets?t={t}")
        DEFAULT_PH_ROOT.mkdir(parents=True, exist_ok=True)
        idx_cache.write_text(json.dumps(data), encoding="utf-8")

    toks = [x for x in (query or "").lower().replace("_", " ").split() if x]
    hits: list[tuple[int, dict[str, Any]]] = []
    for slug, info in data.items():
        if not isinstance(info, dict):
            continue
        name = str(info.get("name", slug))
        cats = [str(c) for c in (info.get("categories") or [])]
        tags = [str(g) for g in (info.get("tags") or [])]
        hay = " ".join([slug.replace("_", " "), name, " ".join(cats), " ".join(tags)]).lower()
        if not toks:
            score = int(info.get("download_count", 0))
        else:
            score = 0
            for tk in toks:
                if tk in slug.lower():
                    score += 5
                elif tk in hay:
                    score += 2
            if score == 0:
                continue
            score = score * 100000 + int(info.get("download_count", 0))
        hits.append((score, {
            "id": slug,
            "name": name,
            "kind": t,
            "source": "polyhaven",
            "license": "CC0 1.0",
            "downloads": int(info.get("download_count", 0)),
            "categories": cats,
            "tags": tags[:10],
        }))
    hits.sort(key=lambda x: -x[0])
    return [h[1] for h in hits[: max(1, limit)]]


def search_ambientcg(query: str, *, asset_type: str = "Material", limit: int = 15) -> list[dict[str, Any]]:
    """Search ambientCG CC0 1.0 materials/models database (zero API key)."""
    q = urllib.parse.urlencode({"q": query, "type": asset_type, "limit": limit, "sort": "Popular"})
    data = _get_json(f"{AMBIENTCG_API}?{q}")
    out: list[dict[str, Any]] = []
    for a in data.get("foundAssets") or []:
        out.append({
            "id": str(a.get("assetId", "")),
            "name": str(a.get("displayName") or a.get("assetId", "")),
            "kind": str(a.get("dataType", asset_type)).lower(),
            "source": "ambientcg",
            "license": "CC0 1.0",
            "downloads": int(a.get("downloadCount", 0)),
            "tags": list(a.get("tags") or [])[:10],
        })
    return out


def fetch_polyhaven_texture(slug: str, *, res: str = "1k", root: Path | None = None) -> dict[str, str]:
    """Download CC0 PBR texture maps (`albedo`, `normal`, `rough`) from Poly Haven into local cache."""
    base = (root if root is not None else DEFAULT_PH_ROOT) / "textures" / slug
    files = _get_json(f"{POLYHAVEN_API}/files/{slug}")
    out: dict[str, str] = {}
    mapping = {
        "albedo": ("Diffuse", "diff"),
        "normal": ("nor_gl", "Normal"),
        "rough": ("Rough", "rough"),
    }
    for key, cand_names in mapping.items():
        slot = next((files.get(cn) for cn in cand_names if isinstance(files.get(cn), dict)), None)
        if not slot:
            continue
        rdict = slot.get(res) or slot.get("1k") or slot.get("2k")
        if not isinstance(rdict, dict):
            continue
        finfo = rdict.get("jpg") or rdict.get("png")
        if not isinstance(finfo, dict) or not finfo.get("url"):
            continue
        ext = "png" if finfo["url"].lower().endswith(".png") else "jpg"
        dst = _download(str(finfo["url"]), base / f"{slug}_{key}_{res}.{ext}")
        out[key] = str(dst)
    if out:
        (base / "meta.json").write_text(json.dumps({"id": slug, "res": res, "license": "CC0 1.0", "maps": out}, indent=2))
    return out


def fetch_polyhaven_model_gltf(slug: str, *, res: str = "1k", root: Path | None = None) -> Path | None:
    """Download a Poly Haven CC0 3D scanned model (`.gltf` + `.bin` + textures) & pack to `.glb`."""
    import base64
    import struct

    base = (root if root is not None else DEFAULT_PH_ROOT) / "models" / slug
    out_glb = (root if root is not None else DEFAULT_PH_ROOT) / "glb" / f"{slug}.glb"
    if out_glb.is_file() and out_glb.stat().st_size > 1024:
        return out_glb

    files = _get_json(f"{POLYHAVEN_API}/files/{slug}")
    gslot = files.get("gltf") or {}
    rdict = gslot.get(res) or gslot.get("1k") or gslot.get("2k")
    if not isinstance(rdict, dict) or "gltf" not in rdict:
        return None
    main = rdict["gltf"]
    gltf_p = _download(str(main["url"]), base / Path(main["url"]).name)
    for rel, inc in (main.get("include") or {}).items():
        if isinstance(inc, dict) and inc.get("url"):
            _download(str(inc["url"]), base / rel)

    # Pack external buffers + texture files into a single self-contained `.glb`!
    doc = json.loads(gltf_p.read_text(encoding="utf-8"))
    buf = bytearray()
    offs: list[int] = []
    for b in doc.get("buffers") or []:
        uri = b.get("uri", "")
        raw = base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:") else (base / uri).read_bytes()
        buf.extend(b"\x00" * ((-len(buf)) % 4))
        offs.append(len(buf))
        buf.extend(raw)
    bvs = doc.setdefault("bufferViews", [])
    for bv in bvs:
        bi = int(bv.get("buffer", 0))
        bv["buffer"] = 0
        bv["byteOffset"] = int(bv.get("byteOffset", 0)) + offs[bi]
    for img in doc.get("images") or []:
        uri = img.get("uri", "")
        if not uri:
            continue
        raw = base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:") else (base / uri).read_bytes()
        buf.extend(b"\x00" * ((-len(buf)) % 4))
        bvs.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(raw)})
        buf.extend(raw)
        img.pop("uri", None)
        img["bufferView"] = len(bvs) - 1
        img["mimeType"] = "image/png" if uri.lower().endswith(".png") else "image/jpeg"
    doc["buffers"] = [{"byteLength": len(buf)}]
    buf.extend(b"\x00" * ((-len(buf)) % 4))
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((-len(jb)) % 4)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(
        struct.pack("<III", 0x46546C67, 2, 28 + len(jb) + len(buf))
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(buf), 0x004E4942)
        + bytes(buf)
    )
    return out_glb


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Search & fetch free CC0 PBR textures & 3D models from Poly Haven / ambientCG.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_s = sub.add_parser("search", help="Search Poly Haven CC0 catalog")
    p_s.add_argument("kind", choices=("textures", "models", "hdris", "ambientcg"))
    p_s.add_argument("query", nargs="*", default=[])
    p_s.add_argument("--limit", type=int, default=15)
    p_ft = sub.add_parser("fetch-texture", help="Download a Poly Haven PBR texture set")
    p_ft.add_argument("slug")
    p_ft.add_argument("--res", default="1k")
    p_fm = sub.add_parser("fetch-model", help="Download & pack a Poly Haven 3D model into GLB")
    p_fm.add_argument("slug")
    p_fm.add_argument("--res", default="1k")
    args = ap.parse_args(argv)

    if args.cmd == "search":
        q = " ".join(args.query)
        rows = search_ambientcg(q, limit=args.limit) if args.kind == "ambientcg" else search_polyhaven(args.kind, q, limit=args.limit)
        for r in rows:
            print(f"{r['id']:<30s} {r['downloads']:>8d} dl  {r['name']}")
        return 0
    if args.cmd == "fetch-texture":
        print(json.dumps(fetch_polyhaven_texture(args.slug, res=args.res), indent=2))
        return 0
    p = fetch_polyhaven_model_gltf(args.slug, res=args.res)
    print(json.dumps({"ok": p is not None, "glb": str(p) if p else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
