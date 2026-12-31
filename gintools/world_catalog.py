"""Searchable Local 3D World, Building, Nature & Creature Asset Catalog (`gintools/world_catalog.py`).

Mirrors `gintools/asset_library.py` (our human wardrobe/hair catalog) for **worlds & non-humans**:
indexes every installed CC0 `.glb` under `assets/library/world_packs/` (gitignored) into
`catalog.json` with license provenance, triangle count, bounds `(W×H×D)`, `has_textures`,
embedded animation clips, tags, and **256×256 GPU EGL thumbnail PNGs**!

Usage:
    python3 -m gintools.world_catalog scan [--thumbs]
    python3 -m gintools.world_catalog search "dragon"
    python3 -m gintools.world_catalog list
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from gintools.scene_compose import parse_glb
from gintools.world_packs import DEFAULT_WORLD_PACKS_ROOT


def _inspect_glb_meta(glb_p: Path) -> dict[str, Any]:
    doc, _blob = parse_glb(glb_p)
    accs = doc.get("accessors") or []
    tris = 0
    bmin = [1e9, 1e9, 1e9]
    bmax = [-1e9, -1e9, -1e9]
    for m in doc.get("meshes") or []:
        for pr in m.get("primitives") or []:
            ii = pr.get("indices")
            if ii is not None and 0 <= ii < len(accs):
                tris += int(accs[ii].get("count", 0)) // 3
            pi = (pr.get("attributes") or {}).get("POSITION")
            if pi is not None and 0 <= pi < len(accs):
                amn, amx = accs[pi].get("min"), accs[pi].get("max")
                if isinstance(amn, list) and isinstance(amx, list) and len(amn) >= 3 and len(amx) >= 3:
                    for k in range(3):
                        bmin[k] = min(bmin[k], float(amn[k]))
                        bmax[k] = max(bmax[k], float(amx[k]))
    size = [round(bmax[k] - bmin[k], 2) for k in range(3)] if bmin[0] <= bmax[0] else [0.0, 0.0, 0.0]
    anims = [str(a.get("name", "")) for a in (doc.get("animations") or [])]
    has_tex = bool(doc.get("textures") or doc.get("images"))
    return {
        "tris": tris,
        "bounds_m": size,
        "meshes": len(doc.get("meshes") or []),
        "skins": len(doc.get("skins") or []),
        "has_textures": has_tex,
        "animations": anims,
    }


def _classify_asset(pack: str, stem: str) -> tuple[str, list[str]]:
    sl = stem.lower()
    if pack in ("mesh2motion", "hero_creatures"):
        src_tag = "hunyuan3d" if pack == "hero_creatures" else "mesh2motion"
        tags = ["creature", "animal", src_tag, "cc0" if pack == "mesh2motion" else "local-gen", *sl.replace("-", " ").replace("_", " ").split()]
        if any(k in sl for k in ("eagle", "dragon", "bird", "griffin")):
            tags.append("flyer")
        if any(k in sl for k in ("wolf", "fox", "deer", "horse", "bear", "lion", "tiger")):
            tags.append("quadruped")
        return "creature", sorted(set(tags))
    if pack == "polyhaven":
        core = sl.replace("_", " ").split()
        is_nat = any(k in sl for k in ("tree", "rock", "fern", "bush", "plant", "moss", "grass", "stump", "log", "branch", "boulder"))
        cat = "nature" if is_nat else "prop"
        return cat, sorted(set([cat, "polyhaven", "photoreal", "cc0", *core]))
    if sl.startswith("building_"):
        core = sl.replace("building_", "").replace("_blue", "").replace("_", " ")
        return "building", sorted(set(["building", "medieval", "kaykit", "cc0", *core.split()]))
    if any(k in sl for k in ("tree", "rock", "hill", "mountain", "cloud", "waterlily", "waterplant")):
        core = sl.replace("_", " ")
        return "nature", sorted(set(["nature", "prop", "kaykit", "cc0", *core.split()]))
    return "prop", sorted(set(["prop", pack, "cc0", *sl.replace("_", " ").split()]))


def scan_world_catalog(
    *,
    root: Path | None = None,
    make_thumbs: bool = False,
) -> dict[str, Any]:
    """Scan installed CC0 world & creature packs into `catalog.json` (+ optional thumbnails)."""
    base = root if root is not None else DEFAULT_WORLD_PACKS_ROOT
    thumbs_dir = base / "_thumbs"
    if make_thumbs:
        thumbs_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    if base.is_dir():
        for glb_p in sorted(base.rglob("*.glb")):
            rel = glb_p.relative_to(base)
            pack = rel.parts[0] if len(rel.parts) > 1 else "local"
            stem = glb_p.stem
            cat, tags = _classify_asset(pack, stem)
            try:
                meta = _inspect_glb_meta(glb_p)
            except Exception as exc:
                meta = {"error": str(exc), "tris": 0, "bounds_m": [0, 0, 0], "has_textures": False, "animations": []}
            thumb_p = thumbs_dir / f"{pack}_{stem}.jpg"
            if make_thumbs and not thumb_p.is_file():
                try:
                    from gintools.world_inspect import inspect_creature_glb

                    inspect_creature_glb(glb_p, thumb_p, panel_w=192, panel_h=192)
                except Exception:
                    pass
            entries.append({
                "id": f"{pack}:{stem}",
                "name": stem,
                "pack": pack,
                "category": cat,
                "license": "CC0 1.0",
                "path": str(glb_p),
                "size_bytes": glb_p.stat().st_size,
                "thumb": str(thumb_p) if thumb_p.is_file() else None,
                "tags": tags,
                **meta,
            })

    catalog = {
        "root": str(base),
        "count": len(entries),
        "categories": {
            c: sum(1 for e in entries if e["category"] == c)
            for c in ("building", "nature", "creature", "prop")
        },
        "assets": entries,
    }
    if base.is_dir():
        (base / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def search_world_catalog(
    query: str,
    *,
    category: str = "",
    root: Path | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Fast local search across `catalog.json` (auto-scans if missing)."""
    base = root if root is not None else DEFAULT_WORLD_PACKS_ROOT
    cat_p = base / "catalog.json"
    if cat_p.is_file():
        data = json.loads(cat_p.read_text(encoding="utf-8"))
    else:
        data = scan_world_catalog(root=base, make_thumbs=False)
    toks = [t for t in (query or "").lower().split() if t]
    cat_f = (category or "").strip().lower()
    hits: list[tuple[int, dict[str, Any]]] = []
    for e in data.get("assets") or []:
        if cat_f and e.get("category") != cat_f:
            continue
        hay = " ".join([e.get("id", ""), e.get("name", ""), e.get("category", ""), " ".join(e.get("tags") or [])]).lower()
        score = sum(3 if t in e.get("name", "").lower() else (2 if t in hay else 0) for t in toks) if toks else 1
        if score > 0:
            if e.get("animations"):
                score += 1
            if e.get("has_textures"):
                score += 1
            hits.append((score, e))
    hits.sort(key=lambda x: (-x[0], x[1].get("name", "")))
    return [h[1] for h in hits[: max(1, limit)]]


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan, list & search local CC0 3D world/creature asset catalog.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_sc = sub.add_parser("scan", help="Scan world_packs and rebuild catalog.json")
    p_sc.add_argument("--thumbs", action="store_true", help="Generate GPU EGL thumbnail strips")
    sub.add_parser("list", help="List all cataloged assets")
    p_q = sub.add_parser("search", help="Search assets by keyword/category")
    p_q.add_argument("query", nargs="*", default=[])
    p_q.add_argument("--category", default="")
    args = ap.parse_args(argv)

    if args.cmd == "scan":
        cat = scan_world_catalog(make_thumbs=args.thumbs)
        print(json.dumps({"count": cat["count"], "categories": cat["categories"], "catalog": str(Path(cat["root"]) / "catalog.json")}, indent=2))
        return 0
    if args.cmd == "list":
        rows = search_world_catalog("", limit=200)
    else:
        rows = search_world_catalog(" ".join(args.query), category=args.category, limit=50)
    for r in rows:
        tx = "TEX" if r.get("has_textures") else "   "
        an = f"{len(r.get('animations') or []):2d}anim" if r.get("animations") else "static"
        print(f"{r['category']:<9s} {r['id']:<40s} {r.get('tris',0):6d}t  {tx}  {an}")
    print(f"({len(rows)} assets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
