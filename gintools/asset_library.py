"""Game-Dev Modular CC0 Asset Library & Search (`gintools/asset_library.py`).

Unifies local assets (`.mhclo`, `.glb`, `.obj`, `.fbx`, `.blend`, PBR textures) and verified
official **CC0** / **CC-BY** open-license asset packs so agents and users can search, fetch,
verify license provenance, and reuse studio-grade clothes, hair, skins, shoes, rigs, and
blendshapes instead of hand-coding every garment from scratch.

Usage (Python):
    from gintools.asset_library import search_assets, install_pack, scan_local_assets
    hits = search_assets("shirt male cc0")
    packs = search_assets("pants", source="catalog")

Usage (CLI):
    python3 -m gintools.asset_library search "shirts"
    python3 -m gintools.asset_library scan
    python3 -m gintools.asset_library install shirts01
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_LIBRARY_ROOT = Path(os.environ.get("GIN_ASSET_LIBRARY", "/home/ginarks/.gintools/assets/library"))
DEFAULT_MPFB_USER_DATA = Path(
    os.environ.get("MPFB_USER_DATA", str(Path.home() / ".config/blender/5.3/extensions/blender_org/mpfb/data"))
)


@dataclass(frozen=True)
class AssetPack:
    id: str
    category: str
    title: str
    license: str
    url: str
    source: str = "makehuman_official"
    gender_fit: str = "unisex"
    tags: tuple[str, ...] = ()
    install_target: str = "mpfb_pack"  # "mpfb_pack" | "library_zip" | "external_info"
    notes: str = ""


# Verified live URLs from http://static.makehumancommunity.org/assets/assetpacks.html
CURATED_PACKS: tuple[AssetPack, ...] = (
    AssetPack(
        id="makehuman_system_assets",
        category="base_system",
        title="MakeHuman Core System Assets (proxies, eyes, teeth, brows)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
        gender_fit="unisex",
        tags=("base", "eyes", "teeth", "eyebrows", "system", "required", "mpfb2"),
        notes="Core required system assets matching MPFB2 topology.",
    ),
    AssetPack(
        id="shirts01",
        category="top",
        title="MakeHuman Shirts & Tops Pack 01 (t-shirts, shirts, tunics)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip",
        gender_fit="unisex",
        tags=("shirt", "top", "tshirt", "tunic", "male", "female", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="pants01",
        category="bottom",
        title="MakeHuman Pants & Trousers Pack 01 (jeans, trousers, shorts)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/pants01/pants01_cc0.zip",
        gender_fit="unisex",
        tags=("pants", "trousers", "jeans", "bottom", "male", "female", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="suits01",
        category="outfit",
        title="MakeHuman Suits & Full Outfits Pack 01 (jackets, formal, uniforms)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/suits01/suits01_cc0.zip",
        gender_fit="unisex",
        tags=("suit", "jacket", "coat", "outfit", "male", "female", "formal", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="shoes01",
        category="shoes",
        title="MakeHuman Shoes & Boots Pack 01 (boots, sneakers, shoes)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/shoes01/shoes01_cc0.zip",
        gender_fit="unisex",
        tags=("shoes", "boots", "footwear", "male", "female", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="hair01",
        category="hair",
        title="MakeHuman Hair Pack 01 (short, medium, long, male & female)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/hair01/hair01_cc0.zip",
        gender_fit="unisex",
        tags=("hair", "short", "male", "female", "braid", "ponytail", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="hair02",
        category="hair",
        title="MakeHuman Hair Pack 02 (expanded community hairstyles)",
        license="CC-BY",
        url="https://files1.makehumancommunity.org/asset_packs/hair02/hair02_ccby.zip",
        gender_fit="unisex",
        tags=("hair", "male", "female", "ccby", "attribution", "mhclo", "mpfb2"),
        notes="CC-BY: requires credit/attribution if redistributed.",
    ),
    AssetPack(
        id="eyebrows01",
        category="eyebrows",
        title="MakeHuman Eyebrows Pack 01 (masculine & feminine brows)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/eyebrows01/eyebrows01_cc0.zip",
        gender_fit="unisex",
        tags=("eyebrows", "brows", "face", "male", "female", "mpfb2"),
    ),
    AssetPack(
        id="eyelashes01",
        category="eyelashes",
        title="MakeHuman Eyelashes Pack 01 (natural & dramatic lashes)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/eyelashes01/eyelashes01_cc0.zip",
        gender_fit="unisex",
        tags=("eyelashes", "lashes", "eyes", "face", "male", "female", "mpfb2"),
    ),
    AssetPack(
        id="skins01",
        category="skin",
        title="MakeHuman PBR Skins Pack 01 (realistic male/female skin textures)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/skins01/skins01_cc0.zip",
        gender_fit="unisex",
        tags=("skin", "pbr", "texture", "face", "male", "female", "mpfb2"),
    ),
    AssetPack(
        id="faceunits01",
        category="blendshapes",
        title="MakeHuman ARKit Face Units 01 (54 facial expression targets)",
        license="CC0",
        url="https://files1.makehumancommunity.org/functional/faceunits01.zip",
        gender_fit="unisex",
        tags=("face", "arkit", "blendshapes", "shapekeys", "expression", "lip-sync", "mpfb2"),
    ),
    AssetPack(
        id="dress01",
        category="outfit",
        title="MakeHuman Dresses Pack 01 (artist-sculpted CC0 dresses & gowns)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/dress01/dress01_cc0.zip",
        gender_fit="female",
        tags=("dress", "gown", "female", "outfit", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="skirts01",
        category="bottom",
        title="MakeHuman Skirts Pack 01 (pleated, mini & long CC0 skirts)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/skirts01/skirts01_cc0.zip",
        gender_fit="female",
        tags=("skirt", "female", "bottom", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="equipment01",
        category="outfit",
        title="MakeHuman Equipment & Armor Pack 01 (fantasy props, belts, gear)",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/equipment01/equipment01_cc0.zip",
        gender_fit="unisex",
        tags=("armor", "equipment", "fantasy", "gear", "belt", "rpg", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="hats01",
        category="outfit",
        title="MakeHuman Hats & Headwear Pack 01",
        license="CC0",
        url="https://files1.makehumancommunity.org/asset_packs/hats01/hats01_cc0.zip",
        gender_fit="unisex",
        tags=("hat", "helmet", "cap", "headwear", "clothes", "mhclo", "mpfb2"),
    ),
    AssetPack(
        id="opensew2_engine",
        category="tool",
        title="OpenSew-2 Parametric 2D Pattern & Cloth Drape Engine (Blender 5.2+)",
        license="GPL-3.0",
        url="https://github.com/MarcelloMorettoni/opensew-2",
        source="github",
        gender_fit="unisex",
        install_target="external_info",
        tags=("cloth", "sewing", "pattern", "cad", "drape", "jacket", "hoodie", "dress", "blender"),
        notes="Auto-measures any body, drafts 100% quad CAD patterns (shirt/hoodie/trousers/jacket/dress/skirt), drapes & transfers weights.",
    ),
    AssetPack(
        id="quaternius_fantasy_outfits",
        category="outfit",
        title="Quaternius Modular Character Outfits - Fantasy (jackets, leather armor, cloaks)",
        license="CC0",
        url="https://quaternius.com/packs/modularcharacteroutfitsfantasy.html",
        source="quaternius",
        gender_fit="unisex",
        install_target="external_info",
        tags=("armor", "cloak", "jacket", "fantasy", "ranger", "modular", "gltf", "fbx", "blend", "cc0"),
        notes="CC0 public domain modular fantasy outfits (FBX/glTF/BLEND) — ideal clean non-AI garment slots!",
    ),
    AssetPack(
        id="quaternius_universal_chars",
        category="base_system",
        title="Quaternius Universal Base Characters (male/female stylized CC0 GLB)",
        license="CC0",
        url="https://quaternius.com/packs/universalbasecharacters.html",
        source="quaternius",
        gender_fit="unisex",
        install_target="external_info",
        tags=("base", "stylized", "lowpoly", "rigged", "male", "female", "glb", "game"),
    ),
    AssetPack(
        id="quaternius_animations",
        category="animation",
        title="Quaternius Universal Animation Library (locomotion, combat, emotes)",
        license="CC0",
        url="https://quaternius.com/packs/universalanimationlibrary.html",
        source="quaternius",
        gender_fit="unisex",
        install_target="external_info",
        tags=("animation", "walk", "run", "combat", "idle", "rig", "game"),
    ),
)

_PACK_BY_ID: dict[str, AssetPack] = {p.id: p for p in CURATED_PACKS}


def _manifest_path(library_root: Path = DEFAULT_LIBRARY_ROOT) -> Path:
    return library_root / "manifest.json"


def load_manifest(library_root: Path = DEFAULT_LIBRARY_ROOT) -> dict[str, Any]:
    mp = _manifest_path(library_root)
    if mp.is_file():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"installed_packs": {}, "local_assets": []}


def save_manifest(data: dict[str, Any], library_root: Path = DEFAULT_LIBRARY_ROOT) -> None:
    library_root.mkdir(parents=True, exist_ok=True)
    _manifest_path(library_root).write_text(json.dumps(data, indent=2), encoding="utf-8")


def scan_local_assets(
    extra_roots: list[Path] | None = None,
    *,
    library_root: Path = DEFAULT_LIBRARY_ROOT,
    mpfb_data_root: Path = DEFAULT_MPFB_USER_DATA,
) -> list[dict[str, Any]]:
    """Index local `.mhclo`, `.glb`, `.obj`, `.fbx`, and `.mhmat` assets with category & source tags."""
    roots = [library_root, mpfb_data_root]
    if extra_roots:
        roots.extend(extra_roots)
    exts = {".mhclo": "mpfb_asset", ".glb": "glb", ".gltf": "gltf", ".obj": "obj", ".fbx": "fbx"}
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in exts:
                continue
            sp = str(p.resolve())
            if sp in seen:
                continue
            seen.add(sp)
            low = sp.lower()
            if any(k in low for k in ("/clothes/", "shirt", "tunic", "jacket", "coat", "dress", "top")):
                cat = "top"
            elif any(k in low for k in ("pant", "trouser", "jean", "skirt", "short")):
                cat = "bottom"
            elif any(k in low for k in ("shoe", "boot", "sandal")):
                cat = "shoes"
            elif any(k in low for k in ("/hair/", "braid", "ponytail", "afro", "bob", "beard")):
                cat = "hair"
            elif any(k in low for k in ("suit", "outfit", "armor", "uniform")):
                cat = "outfit"
            elif any(k in low for k in ("eyebrow", "brow")):
                cat = "eyebrows"
            else:
                cat = "misc"
            gender = "male" if any(k in low for k in ("male", "_m_", "men", "guy", "beard")) and "female" not in low else (
                "female" if any(k in low for k in ("female", "_f_", "women", "dress", "skirt")) else "unisex"
            )
            found.append({
                "name": p.stem,
                "path": str(p),
                "format": ext.lstrip("."),
                "category": cat,
                "gender_fit": gender,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "source": "mpfb_local" if str(mpfb_data_root) in sp else "local_library",
            })
    return found


def search_assets(
    query: str = "",
    *,
    category: str = "",
    license_filter: str = "",
    source: str = "all",
    library_root: Path = DEFAULT_LIBRARY_ROOT,
    mpfb_data_root: Path = DEFAULT_MPFB_USER_DATA,
) -> dict[str, Any]:
    """Search curated CC0/CC-BY packs + indexed local `.mhclo`/`.glb` assets."""
    tokens = [t.strip().lower() for t in query.replace(",", " ").split() if t.strip()]
    cat_f = category.strip().lower()
    lic_f = license_filter.strip().lower()
    manifest = load_manifest(library_root)
    installed = manifest.get("installed_packs", {})

    def _matches(text: str, cat: str, lic: str = "") -> bool:
        if cat_f and cat.lower() != cat_f:
            return False
        if lic_f and lic_f not in lic.lower():
            return False
        if not tokens:
            return True
        low = text.lower()
        return all(tok in low for tok in tokens)

    pack_hits = []
    if source in ("all", "catalog"):
        for pk in CURATED_PACKS:
            blob = " ".join([pk.id, pk.category, pk.title, pk.license, pk.gender_fit, *pk.tags, pk.notes])
            if _matches(blob, pk.category, pk.license):
                d = asdict(pk)
                d["tags"] = list(pk.tags)
                d["installed"] = pk.id in installed
                pack_hits.append(d)

    local_hits = []
    if source in ("all", "local"):
        for item in scan_local_assets(library_root=library_root, mpfb_data_root=mpfb_data_root):
            blob = f"{item['name']} {item['category']} {item['gender_fit']} {item['format']} {item['path']}"
            if _matches(blob, item["category"], "local"):
                local_hits.append(item)

    return {
        "query": query,
        "packs": pack_hits,
        "local": local_hits[:60],
        "local_total": len(local_hits),
        "installed_pack_ids": sorted(installed.keys()),
    }


def install_pack(
    pack_id: str,
    *,
    library_root: Path = DEFAULT_LIBRARY_ROOT,
    mpfb_data_root: Path = DEFAULT_MPFB_USER_DATA,
    timeout: int = 120,
    cc0_only: bool = True,
) -> dict[str, Any]:
    """Download & safely extract an official MakeHuman CC0 asset pack into `library_root/packs/<id>`."""
    pk = _PACK_BY_ID.get(pack_id.strip())
    if pk is None:
        raise ValueError(f"Unknown pack_id={pack_id!r}. Available: {sorted(_PACK_BY_ID.keys())}")
    if pk.install_target == "external_info":
        return {"ok": False, "pack_id": pk.id, "reason": "External pack page — download manually", "url": pk.url}
    if cc0_only and pk.license.upper() != "CC0":
        raise ValueError(f"Pack {pk.id} has license {pk.license!r}; pass cc0_only=False to allow attribution packs.")

    zip_dir = library_root / "zips"
    pack_dir = library_root / "packs" / pk.id
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / f"{pk.id}.zip"

    if not zip_path.is_file() or zip_path.stat().st_size < 1024:
        req = urllib.request.Request(pk.url, headers={"User-Agent": "GinTools-AssetLibrary/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)

    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Guard against zip-slip paths
        for info in zf.infolist():
            dest = (pack_dir / info.filename).resolve()
            if not str(dest).startswith(str(pack_dir.resolve())):
                raise RuntimeError(f"Unsafe zip entry rejected: {info.filename}")
        zf.extractall(pack_dir)

    mhclo_count = len(list(pack_dir.rglob("*.mhclo")))
    target_count = len(list(pack_dir.rglob("*.target*")))
    manifest = load_manifest(library_root)
    manifest.setdefault("installed_packs", {})[pk.id] = {
        "id": pk.id,
        "title": pk.title,
        "category": pk.category,
        "license": pk.license,
        "url": pk.url,
        "zip_path": str(zip_path),
        "extract_dir": str(pack_dir),
        "mhclo_count": mhclo_count,
        "target_count": target_count,
    }
    save_manifest(manifest, library_root)
    return {
        "ok": True,
        "pack_id": pk.id,
        "license": pk.license,
        "extract_dir": str(pack_dir),
        "zip_mb": round(zip_path.stat().st_size / (1024.0 * 1024.0), 2),
        "mhclo_count": mhclo_count,
        "target_count": target_count,
    }


def _main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Game-Dev CC0 Asset Library & Search")
    sub = p.add_subparsers(dest="cmd", required=True)
    s_p = sub.add_parser("search")
    s_p.add_argument("query", nargs="*", default=[])
    s_p.add_argument("--category", default="")
    s_p.add_argument("--license", default="")
    s_p.add_argument("--source", choices=("all", "catalog", "local"), default="all")
    sub.add_parser("scan")
    i_p = sub.add_parser("install")
    i_p.add_argument("pack_id")
    i_p.add_argument("--allow-ccby", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "search":
        res = search_assets(" ".join(args.query), category=args.category, license_filter=args.license, source=args.source)
        print(json.dumps(res, indent=2))
    elif args.cmd == "scan":
        items = scan_local_assets()
        print(json.dumps({"total": len(items), "sample": items[:30]}, indent=2))
    elif args.cmd == "install":
        res = install_pack(args.pack_id, cc0_only=not args.allow_ccby)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
