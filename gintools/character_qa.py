"""Automated 3D Character GLB QA Gate (`gintools/character_qa.py`).

Pure-Python binary glTF inspector (zero Blender startup overhead — runs in ~50ms!) inspired by
`BYORig`'s Gate-2B/3B verification suite. Checks:
  - Mesh / node inventory & stray helper mesh detection (e.g. Blender `Icosphere`)
  - Total vertices, triangles, bounding box height & ground contact (`min_y ≈ 0`)
  - Material `alphaMode` sanity (`OPAQUE` on solid skin/outfit/attached parts vs `MASK`/`BLEND`
    on hair/brows/lashes)
  - Embedded texture count & max dimensions (PNG/JPEG header sniff)
  - Skin/armature joint count, `<= 4` bone influence compliance, unweighted vertices, and
    weight-normalization drift
  - Rigid skull lock check (`Eyes`/brows/lashes should be locked cleanly to `head`)
  - Embedded `animations[]` clips
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_ALPHA_OK_HINTS = ("hair", "brow", "lash", "braid", "bob", "crop", "long", "messy", "curly", "beard", "mustache")
_SOLID_HINTS = ("body", "head", "skin", "outfit", "armor", "cuirass", "cape", "hood", "glove", "boot", "eye", "attached_", "sword", "dagger", "helmet")


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid binary GLB: {path}")
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_off = 20 + j_len
    bin_data = b""
    if bin_off + 8 <= len(raw):
        b_len, b_type = struct.unpack_from("<II", raw, bin_off)
        if b_type == 0x004E4942:
            bin_data = raw[bin_off + 8 : bin_off + 8 + b_len]
    return doc, bin_data


def _read_accessor(doc: dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMP_DTYPE[acc["componentType"]])
    n_comp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or (dtype.itemsize * n_comp))
    if stride == dtype.itemsize * n_comp:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
        return arr.reshape(count, n_comp) if n_comp > 1 else arr
    out = np.empty((count, n_comp), dtype=dtype)
    for i in range(count):
        s = offset + i * stride
        out[i] = np.frombuffer(bin_data, dtype=dtype, count=n_comp, offset=s)
    return out


def _image_size(data: bytes) -> tuple[int, int] | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack_from(">II", data, 16)
        return int(w), int(h)
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack_from(">HH", data, i + 5)
                return int(w), int(h)
            seg_len = struct.unpack_from(">H", data, i + 2)[0]
            i += 2 + seg_len
    return None


def audit_character_glb(path: str | Path) -> dict[str, Any]:
    """Run automated QA checks on any character `.glb` and return a structured audit report."""
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "grade": "FAIL", "error": f"File not found: {p}"}

    doc, bin_data = _read_glb(p)
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    mats = doc.get("materials", [])
    skins = doc.get("skins", [])
    anims = [a.get("name", f"anim_{i}") for i, a in enumerate(doc.get("animations", []))]

    issues: list[str] = []
    warnings: list[str] = []

    stray_meshes: list[str] = []
    mesh_reports: list[dict[str, Any]] = []
    total_verts = 0
    total_tris = 0
    y_min, y_max = float("inf"), float("-inf")
    max_influences_global = 0
    unweighted_verts = 0
    weight_drift_verts = 0
    head_locked_ok: dict[str, float] = {}

    joint_names_by_skin: list[list[str]] = []
    for sk in skins:
        joint_names_by_skin.append([nodes[j].get("name", f"j{j}") for j in sk.get("joints", [])])

    mesh_to_skin: dict[int, int] = {}
    for nd in nodes:
        if "mesh" in nd and "skin" in nd:
            mesh_to_skin[nd["mesh"]] = nd["skin"]

    for mi, m in enumerate(meshes):
        mname = m.get("name", f"mesh_{mi}")
        if mname.lower() == "icosphere":
            stray_meshes.append(mname)
        m_verts = 0
        m_tris = 0
        m_unw = 0
        m_max_inf = 0
        m_alpha_modes: set[str] = set()
        sk_idx = mesh_to_skin.get(mi)
        j_names = joint_names_by_skin[sk_idx] if sk_idx is not None and sk_idx < len(joint_names_by_skin) else []
        head_j = next((ji for ji, jn in enumerate(j_names) if jn.lower() == "head"), None)
        head_dom_hits = 0
        head_dom_tot = 0

        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                pos = _read_accessor(doc, bin_data, attrs["POSITION"])
                m_verts += int(len(pos))
                if len(pos):
                    y_min = min(y_min, float(pos[:, 1].min()))
                    y_max = max(y_max, float(pos[:, 1].max()))
            if "indices" in prim:
                acc = doc["accessors"][prim["indices"]]
                m_tris += int(acc["count"]) // 3
            if "material" in prim and prim["material"] < len(mats):
                mat = mats[prim["material"]]
                am = mat.get("alphaMode", "OPAQUE")
                m_alpha_modes.add(am)
                mat_low = (mat.get("name", "") + " " + mname).lower()
                if am == "BLEND" and any(h in mat_low for h in _SOLID_HINTS) and not any(h in mat_low for h in _ALPHA_OK_HINTS):
                    warnings.append(f"solid mesh/material '{mname}/{mat.get('name', '')}' uses alphaMode=BLEND")

            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                wts = _read_accessor(doc, bin_data, attrs["WEIGHTS_0"]).astype(np.float32)
                jts = _read_accessor(doc, bin_data, attrs["JOINTS_0"])
                if "WEIGHTS_1" in attrs:
                    wts2 = _read_accessor(doc, bin_data, attrs["WEIGHTS_1"]).astype(np.float32)
                    nz = (wts > 1e-4).sum(axis=1) + (wts2 > 1e-4).sum(axis=1)
                    wsum = wts.sum(axis=1) + wts2.sum(axis=1)
                else:
                    nz = (wts > 1e-4).sum(axis=1)
                    wsum = wts.sum(axis=1)
                m_max_inf = max(m_max_inf, int(nz.max()) if len(nz) else 0)
                m_unw += int((wsum < 0.01).sum())
                weight_drift_verts += int(((wsum >= 0.01) & (np.abs(wsum - 1.0) > 0.03)).sum())
                if head_j is not None and any(k in mname.lower() for k in ("eye", "brow", "lash")):
                    is_head = ((jts == head_j) & (wts >= 0.98)).any(axis=1)
                    head_dom_hits += int(is_head.sum())
                    head_dom_tot += int(len(wts))

        if head_dom_tot > 0:
            frac = head_dom_hits / head_dom_tot
            head_locked_ok[mname] = round(frac, 3)
            if frac < 0.95:
                issues.append(f"'{mname}' only {frac*100:.1f}% locked rigidly to head bone")

        total_verts += m_verts
        total_tris += m_tris
        unweighted_verts += m_unw
        max_influences_global = max(max_influences_global, m_max_inf)
        morph_count = len(m["primitives"][0].get("targets", [])) if m.get("primitives") else 0
        morph_names = m.get("extras", {}).get("targetNames", []) if morph_count else []
        mesh_reports.append(
            {
                "name": mname,
                "verts": m_verts,
                "tris": m_tris,
                "skinned": sk_idx is not None,
                "max_influences": m_max_inf,
                "unweighted": m_unw,
                "morph_targets": morph_count,
                "morph_names": morph_names,
                "alpha_modes": sorted(m_alpha_modes),
            }
        )

    if stray_meshes:
        warnings.append(f"stray helper mesh(es) present: {', '.join(stray_meshes)}")
    if max_influences_global > 4:
        issues.append(f"max bone influences per vertex is {max_influences_global} (> 4 Pure-LBS limit)")
    if unweighted_verts > 0:
        warnings.append(f"{unweighted_verts} skinned vertex/vertices have zero bone weight")
    if weight_drift_verts > 20:
        warnings.append(f"{weight_drift_verts} vertex/vertices have non-normalized weights (|sum-1| > 0.03)")

    # Texture size audit
    max_tex = [0, 0]
    for img in doc.get("images", []):
        bvi = img.get("bufferView")
        if bvi is None:
            continue
        bv = doc["bufferViews"][bvi]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        sz = _image_size(bin_data[off : off + ln])
        if sz:
            if sz[0] * sz[1] > max_tex[0] * max_tex[1]:
                max_tex = [sz[0], sz[1]]

    height_m = round(y_max - y_min, 3) if y_max > y_min else 0.0
    ground_y = round(y_min, 4) if y_min < float("inf") else 0.0
    if skins and abs(ground_y) > 0.08:
        warnings.append(f"character min_y={ground_y:+.3f}m (expected near 0.0m ground contact)")

    # Rig-to-mesh height sanity check: catch boot-cropped/shifted skeleton bugs automatically!
    pelvis_y = None
    root_y = None
    if skins:
        for nd in nodes:
            nm = (nd.get("name") or "").lower()
            tr = nd.get("translation")
            if nm == "root" and tr and len(tr) >= 2:
                root_y = round(float(tr[1]), 3)
            elif nm == "pelvis" and tr and len(tr) >= 2:
                pelvis_y = round(float(tr[1]), 3)
        if root_y is not None and height_m > 0.5 and abs(root_y - ground_y) > 0.14 * height_m:
            issues.append(f"armature Root y={root_y:.3f}m drifted far from floor min_y={ground_y:.3f}m (misaligned rig!)")

    grade = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "ok": grade != "FAIL",
        "grade": grade,
        "file": str(p),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        "meshes": len(meshes),
        "total_verts": total_verts,
        "total_tris": total_tris,
        "height_m": height_m,
        "ground_y": ground_y,
        "textures": len(doc.get("images", [])),
        "max_tex_px": max_tex,
        "skins": len(skins),
        "joints": sum(len(j) for j in joint_names_by_skin),
        "max_influences": max_influences_global,
        "unweighted_verts": unweighted_verts,
        "weight_drift_verts": weight_drift_verts,
        "head_locked_ratio": head_locked_ok,
        "morph_targets": max((mr["morph_targets"] for mr in mesh_reports), default=0),
        "animations": anims,
        "issues": issues,
        "warnings": warnings,
        "mesh_details": mesh_reports,
    }


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("usage: python3 -m gintools.character_qa <model.glb>")
        raise SystemExit(2)
    rep = audit_character_glb(sys.argv[1])
    print(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep.get("ok") else 1)


if __name__ == "__main__":
    main()
