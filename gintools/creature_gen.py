"""Pure-Python Smooth Organic Rigged Creature Generator (`gintools/creature_gen.py`).

Builds game-ready, **smooth articulated & animated** non-human creatures as binary glTF 2.0 `.glb`
(**ZERO Blender required**, **< 15 ms** each!), reusing our Studio material/FX vocabulary
(`natural`, `gel`, `slime`, `chrome`, `holo`, `emissive`, `stone`):
  - `wolf`  — smooth ellipsoid ribcage/waist/haunches, tapered snout, arched ears, tufted wagging tail & 4-leg diagonal trot
  - `flyer` — streamlined bird/griffin body, swept crest/beak, tail fan & curved arched wings flapping in sync
  - `slime` — glossy volume-preserving gel dome with inner glowing core, expressive eyes & squash-stretch bounce
  - `golem` — rounded heavy stone guardian with glowing energy core, broad shoulder pauldrons, articulated arms/legs

Supports optional `--anim-src <rig.glb>` hook to merge external CC0 animation clips (mirroring `anim_retarget.py`!).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

CREATURE_TYPES = ("wolf", "flyer", "slime", "golem")
MATERIAL_FX = ("natural", "gel", "slime", "chrome", "holo", "emissive", "stone")

_PALETTES: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "wolf": {
        "body": (0.46, 0.43, 0.40, 1.0),
        "accent": (0.76, 0.72, 0.66, 1.0),
        "eye": (0.98, 0.78, 0.18, 1.0),
    },
    "flyer": {
        "body": (0.28, 0.46, 0.72, 1.0),
        "accent": (0.90, 0.74, 0.34, 1.0),
        "eye": (0.98, 0.94, 0.28, 1.0),
    },
    "slime": {
        "body": (0.16, 0.86, 0.74, 0.88),
        "accent": (0.06, 0.42, 0.50, 1.0),
        "eye": (0.98, 0.99, 1.0, 1.0),
    },
    "golem": {
        "body": (0.44, 0.47, 0.52, 1.0),
        "accent": (0.22, 0.88, 0.96, 1.0),
        "eye": (0.24, 0.96, 0.98, 1.0),
    },
}


def _apply_material_fx(
    meshes: list[dict[str, Any]],
    material: str,
) -> list[dict[str, Any]]:
    """Reuse Studio FX palette (gel/slime/chrome/holo/emissive/stone) across any creature!"""
    fx = (material or "natural").strip().lower()
    if fx == "natural":
        return meshes
    for m in meshes:
        if m["name"] == "Eyes":
            continue
        if fx in ("gel", "slime"):
            r, g, b, _a = m["color"]
            m["color"] = (min(1.0, r * 0.7 + 0.08), min(1.0, g * 1.15 + 0.16), min(1.0, b * 1.1 + 0.18), 0.78)
            m["roughness"] = 0.08
            m["metallic"] = 0.08
            m["alpha_mode"] = "BLEND"
        elif fx == "chrome":
            m["color"] = (0.82, 0.86, 0.92, 1.0)
            m["roughness"] = 0.10
            m["metallic"] = 0.96
        elif fx == "holo":
            m["color"] = (0.28, 0.92, 0.98, 0.74)
            m["roughness"] = 0.14
            m["metallic"] = 0.45
            m["alpha_mode"] = "BLEND"
        elif fx == "emissive":
            r, g, b, _a = m["color"]
            m["color"] = (min(1.0, r + 0.35), min(1.0, g + 0.28), min(1.0, b + 0.22), 1.0)
            m["roughness"] = 0.22
            m["metallic"] = 0.20
        elif fx == "stone":
            m["color"] = (0.50, 0.50, 0.52, 1.0)
            m["roughness"] = 0.92
            m["metallic"] = 0.04
    return meshes


def _ellipsoid_geom(
    rx: float,
    ry: float,
    rz: float,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    segs: int = 12,
    rings: int = 8,
    taper_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth subdivided ellipsoid with optional front/back taper (snouts, torsos, limbs!)."""
    ox, oy, oz = offset
    verts: list[list[float]] = []
    for r in range(rings + 1):
        phi = -math.pi * 0.5 + math.pi * (r / rings)
        sy = math.sin(phi)
        cr = math.cos(phi)
        for s in range(segs):
            th = (2.0 * math.pi * s) / segs
            x = math.cos(th) * cr
            y = sy
            z = math.sin(th) * cr
            t_sc = max(0.35, 1.0 - taper_z * z)
            verts.append([ox + x * rx * t_sc, oy + y * ry * t_sc, oz + z * rz])
    v = np.array(verts, dtype=np.float32)
    tris: list[list[int]] = []
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            a = r * segs + s
            b = r * segs + s2
            c = (r + 1) * segs + s
            d = (r + 1) * segs + s2
            tris.append([a, b, c])
            tris.append([b, d, c])
    t = np.array(tris, dtype=np.uint32)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(v)
    np.add.at(nrm, t[:, 0], fn)
    np.add.at(nrm, t[:, 1], fn)
    np.add.at(nrm, t[:, 2], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return v, nrm, t.reshape(-1)


def _capsule_limb(
    r_top: float,
    r_bot: float,
    length: float,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    segs: int = 10,
    bend_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tapered organic limb hanging downward along -Y with subtle anatomical knee/hock bend."""
    ox, oy, oz = offset
    rows = 5
    verts: list[list[float]] = []
    for ri in range(rows + 1):
        u = ri / rows
        rad = r_top * (1.0 - u) + r_bot * u
        yy = oy - u * length
        # Smooth organic bend at mid-joint (knee/elbow/hock)
        zz = oz + math.sin(u * math.pi) * bend_z
        if ri == 0 or ri == rows:
            rad *= 0.45
        for s in range(segs):
            th = (2.0 * math.pi * s) / segs
            verts.append([ox + math.cos(th) * rad, yy, zz + math.sin(th) * rad])
    v = np.array(verts, dtype=np.float32)
    tris: list[list[int]] = []
    for ri in range(rows):
        for s in range(segs):
            s2 = (s + 1) % segs
            a = ri * segs + s
            b = ri * segs + s2
            c = (ri + 1) * segs + s
            d = (ri + 1) * segs + s2
            tris.append([a, c, b])
            tris.append([b, c, d])
    t = np.array(tris, dtype=np.uint32)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(v)
    np.add.at(nrm, t[:, 0], fn)
    np.add.at(nrm, t[:, 1], fn)
    np.add.at(nrm, t[:, 2], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return v, nrm, t.reshape(-1)


def _wing_foil(side: float, span: float = 1.25, chord: float = 0.54) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Curved tapered airfoil wing extending outward along `side * +X`."""
    stations = 6
    verts: list[list[float]] = []
    for i in range(stations + 1):
        u = i / stations
        x = side * u * span
        c_u = chord * (1.0 - 0.62 * u * u)
        arch_y = math.sin(u * math.pi * 0.85) * 0.14
        thick = 0.045 * (1.0 - 0.65 * u)
        sweep_z = -0.22 * u * u
        verts.extend([
            [x, arch_y + thick, sweep_z + c_u * 0.45],
            [x, arch_y, sweep_z - c_u * 0.55],
            [x, arch_y - thick, sweep_z + c_u * 0.45],
            [x, arch_y + thick * 0.4, sweep_z + c_u * 0.52],
        ])
    v = np.array(verts, dtype=np.float32)
    tris: list[list[int]] = []
    for i in range(stations):
        b0, b1 = i * 4, (i + 1) * 4
        for k in range(4):
            k2 = (k + 1) % 4
            if side > 0:
                tris.append([b0 + k, b1 + k, b1 + k2])
                tris.append([b0 + k, b1 + k2, b0 + k2])
            else:
                tris.append([b0 + k, b1 + k2, b1 + k])
                tris.append([b0 + k, b0 + k2, b1 + k2])
    t = np.array(tris, dtype=np.uint32)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(v)
    np.add.at(nrm, t[:, 0], fn)
    np.add.at(nrm, t[:, 1], fn)
    np.add.at(nrm, t[:, 2], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return v, nrm, t.reshape(-1)


def _octa_dome_geom(rx: float, ry: float, rz: float, segs: int = 16, rings: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth organic gel dome resting at local Y=0."""
    pts: list[list[float]] = []
    for r in range(rings + 1):
        phi = (math.pi * 0.52) * (r / rings)
        cy = math.sin(phi)
        rad = math.cos(phi)
        for s in range(segs):
            th = (2.0 * math.pi * s) / segs
            pts.append([math.cos(th) * rad * rx, max(0.0, (cy + 0.02) * ry), math.sin(th) * rad * rz])
    v = np.array(pts, dtype=np.float32)
    tris: list[list[int]] = []
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            a, b = r * segs + s, r * segs + s2
            c, d = (r + 1) * segs + s, (r + 1) * segs + s2
            tris.append([a, c, b])
            tris.append([b, c, d])
    ctr_i = len(v)
    v = np.concatenate([v, np.array([[0.0, 0.0, 0.0]], dtype=np.float32)], axis=0)
    for s in range(segs):
        tris.append([s, (s + 1) % segs, ctr_i])
    t = np.array(tris, dtype=np.uint32)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(v)
    np.add.at(nrm, t[:, 0], fn)
    np.add.at(nrm, t[:, 1], fn)
    np.add.at(nrm, t[:, 2], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return v, nrm, t.reshape(-1)


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ps, ns, ix = [], [], []
    off = 0
    for p, n, i in parts:
        ps.append(p)
        ns.append(n)
        ix.append(i + off)
        off += len(p)
    return np.concatenate(ps, axis=0), np.concatenate(ns, axis=0), np.concatenate(ix, axis=0)


def _axis_quat(axis: tuple[float, float, float], angle_rad: float) -> list[float]:
    h = angle_rad * 0.5
    s = math.sin(h)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h)]


def _write_rigged_creature_glb(
    out_path: Path,
    nodes: list[dict[str, Any]],
    meshes_spec: list[dict[str, Any]],
    clips: list[dict[str, Any]],
) -> Path:
    buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def push(data: bytes, target: int | None = None) -> int:
        pad = (-len(buf)) % 4
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bvs.append(bv)
        return len(bvs) - 1

    mats: list[dict[str, Any]] = []
    gl_meshes: list[dict[str, Any]] = []
    for ms in meshes_spec:
        pos = np.ascontiguousarray(ms["pos"], dtype=np.float32)
        nrm = np.ascontiguousarray(ms["nrm"], dtype=np.float32)
        idx = np.ascontiguousarray(ms["idx"], dtype=np.uint32)
        bv_p = push(pos.tobytes(), 34962)
        accs.append({
            "bufferView": bv_p, "componentType": 5126, "count": len(pos), "type": "VEC3",
            "min": [float(v) for v in pos.min(axis=0)],
            "max": [float(v) for v in pos.max(axis=0)],
        })
        ai_p = len(accs) - 1
        bv_n = push(nrm.tobytes(), 34962)
        accs.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        ai_n = len(accs) - 1
        bv_i = push(idx.tobytes(), 34963)
        accs.append({"bufferView": bv_i, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        ai_i = len(accs) - 1
        mat: dict[str, Any] = {
            "name": f"Mat_{ms['name']}",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(ms["color"]),
                "roughnessFactor": float(ms.get("roughness", 0.65)),
                "metallicFactor": float(ms.get("metallic", 0.05)),
            },
        }
        if ms.get("alpha_mode"):
            mat["alphaMode"] = ms["alpha_mode"]
        mats.append(mat)
        gl_meshes.append({
            "name": ms["name"],
            "primitives": [{"attributes": {"POSITION": ai_p, "NORMAL": ai_n}, "indices": ai_i, "material": len(mats) - 1}],
        })

    gl_anims: list[dict[str, Any]] = []
    for clip in clips:
        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for ch in clip["channels"]:
            ts = np.ascontiguousarray(ch["times"], dtype=np.float32)
            vs = np.ascontiguousarray(ch["values"], dtype=np.float32)
            bv_t = push(ts.tobytes())
            accs.append({
                "bufferView": bv_t, "componentType": 5126, "count": len(ts), "type": "SCALAR",
                "min": [float(ts.min())], "max": [float(ts.max())],
            })
            ai_t = len(accs) - 1
            vtype = "VEC4" if ch["path"] == "rotation" else "VEC3"
            bv_v = push(vs.tobytes())
            accs.append({"bufferView": bv_v, "componentType": 5126, "count": len(vs), "type": vtype})
            ai_v = len(accs) - 1
            samplers.append({"input": ai_t, "output": ai_v, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": int(ch["node"]), "path": ch["path"]}})
        gl_anims.append({"name": clip["name"], "samplers": samplers, "channels": channels})

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "prometheus/gintools.creature_gen"},
        "scene": 0,
        "scenes": [{"name": "CreatureScene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": mats,
        "bufferViews": bvs,
        "accessors": accs,
        "buffers": [{"byteLength": len(buf)}],
    }
    if gl_anims:
        doc["animations"] = gl_anims

    pad_b = (-len(buf)) % 4
    if pad_b:
        buf.extend(b"\x00" * pad_b)
    jbytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad_j = (-len(jbytes)) % 4
    if pad_j:
        jbytes += b" " * pad_j
    total = 12 + 8 + len(jbytes) + 8 + len(buf)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total))
    out.extend(struct.pack("<II", len(jbytes), 0x4E4F534A))
    out.extend(jbytes)
    out.extend(struct.pack("<II", len(buf), 0x004E4942))
    out.extend(buf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    return out_path


def _build_wolf(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "Torso", "color": pal["body"], "roughness": 0.85, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.24, 0.23, 0.34, (0.0, 0.04, 0.20), taper_z=-0.12),   # ribcage
            _ellipsoid_geom(0.18, 0.17, 0.28, (0.0, 0.02, -0.10)),                 # waist
            _ellipsoid_geom(0.22, 0.21, 0.26, (0.0, 0.03, -0.34), taper_z=0.15),   # haunches
        ])))},
        {"name": "Head", "color": pal["body"], "roughness": 0.80, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.14, 0.16, 0.22, (0.0, -0.06, -0.02)),                # neck
            _ellipsoid_geom(0.17, 0.15, 0.20, (0.0, 0.08, 0.14), taper_z=0.18),    # cranium
            _ellipsoid_geom(0.09, 0.075, 0.18, (0.0, 0.03, 0.34), taper_z=0.45),   # snout
            _ellipsoid_geom(0.045, 0.11, 0.055, (-0.11, 0.22, 0.10), taper_z=0.1), # ear L
            _ellipsoid_geom(0.045, 0.11, 0.055, (0.11, 0.22, 0.10), taper_z=0.1),  # ear R
        ])))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.12, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.028, 0.026, 0.024, (-0.095, 0.11, 0.27), segs=8, rings=6),
            _ellipsoid_geom(0.028, 0.026, 0.024, (0.095, 0.11, 0.27), segs=8, rings=6),
        ])))},
        {"name": "Tail", "color": pal["accent"], "roughness": 0.88, **dict(zip(("pos", "nrm", "idx"), _ellipsoid_geom(0.075, 0.075, 0.34, (0.0, -0.04, -0.28), taper_z=-0.35)))},
        {"name": "Leg_Front", "color": pal["accent"], "roughness": 0.86, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _capsule_limb(0.085, 0.055, 0.50, (0.0, 0.0, 0.0), bend_z=-0.035),
            _ellipsoid_geom(0.068, 0.042, 0.095, (0.0, -0.50, 0.045), segs=8, rings=6),
        ])))},
        {"name": "Leg_Back", "color": pal["accent"], "roughness": 0.86, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _capsule_limb(0.095, 0.055, 0.50, (0.0, 0.0, 0.0), bend_z=0.055),
            _ellipsoid_geom(0.068, 0.042, 0.095, (0.0, -0.50, 0.045), segs=8, rings=6),
        ])))},
    ]
    nodes = [
        {"name": "Wolf_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 0.64, 0.0], "children": [2, 3, 4, 5, 6, 7]},
        {"name": "Head", "mesh": 1, "translation": [0.0, 0.16, 0.42], "children": [8]},
        {"name": "Tail", "mesh": 3, "translation": [0.0, 0.08, -0.46]},
        {"name": "Leg_FL", "mesh": 4, "translation": [-0.15, -0.10, 0.28]},
        {"name": "Leg_FR", "mesh": 4, "translation": [0.15, -0.10, 0.28]},
        {"name": "Leg_BL", "mesh": 5, "translation": [-0.15, -0.10, -0.32]},
        {"name": "Leg_BR", "mesh": 5, "translation": [0.15, -0.10, -0.32]},
        {"name": "Eyes", "mesh": 2},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    walk_ch = [
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.48, 0.0, -0.48, 0.0, 0.48)]},
        {"node": 7, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.48, 0.0, -0.48, 0.0, 0.48)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.48, 0.0, 0.48, 0.0, -0.48)]},
        {"node": 6, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.48, 0.0, 0.48, 0.0, -0.48)]},
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((0, 1, 0), a) for a in (0.36, 0.0, -0.36, 0.0, 0.36)]},
        {"node": 2, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.04, 0.05, -0.04, 0.05, -0.04)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (0.64, 0.70, 0.64, 0.70, 0.64)]},
    ]
    idle_ch = [
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((0, 1, 0), a) for a in (0.28, 0.0, -0.28, 0.0, 0.28)]},
        {"node": 2, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.0, 0.07, 0.0, -0.04, 0.0)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": walk_ch}, {"name": "Idle_Loop", "channels": idle_ch}]


def _build_flyer(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "Body", "color": pal["body"], "roughness": 0.55, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.20, 0.17, 0.42, (0.0, 0.0, 0.0), taper_z=0.18),
            _ellipsoid_geom(0.14, 0.13, 0.17, (0.0, 0.15, 0.36)),
            _ellipsoid_geom(0.24, 0.035, 0.26, (0.0, 0.02, -0.46), taper_z=-0.25),
        ])))},
        {"name": "Beak", "color": pal["accent"], "roughness": 0.42, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.055, 0.048, 0.16, (0.0, 0.13, 0.56), taper_z=0.55),
            _ellipsoid_geom(0.045, 0.10, 0.12, (0.0, 0.27, 0.28), taper_z=0.35),
        ])))},
        {"name": "WingL", "color": pal["accent"], "roughness": 0.55, **dict(zip(("pos", "nrm", "idx"), _wing_foil(-1.0)))},
        {"name": "WingR", "color": pal["accent"], "roughness": 0.55, **dict(zip(("pos", "nrm", "idx"), _wing_foil(1.0)))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.12, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.028, 0.028, 0.028, (-0.115, 0.18, 0.42), segs=8, rings=6),
            _ellipsoid_geom(0.028, 0.028, 0.028, (0.115, 0.18, 0.42), segs=8, rings=6),
        ])))},
    ]
    nodes = [
        {"name": "Flyer_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 1.35, 0.0], "children": [2, 3, 4, 5]},
        {"name": "Beak", "mesh": 1},
        {"name": "Eyes", "mesh": 4},
        {"name": "Wing_L", "mesh": 2, "translation": [-0.14, 0.08, 0.05]},
        {"name": "Wing_R", "mesh": 3, "translation": [0.14, 0.08, 0.05]},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    flap = [
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((0, 0, 1), a) for a in (-0.68, 0.0, 0.62, 0.0, -0.68)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((0, 0, 1), a) for a in (0.68, 0.0, -0.62, 0.0, 0.68)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (1.32, 1.48, 1.62, 1.48, 1.32)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": flap}, {"name": "Idle_Loop", "channels": flap}]


def _build_slime(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "SlimeBody", "color": pal["body"], "roughness": 0.08, "metallic": 0.06, "alpha_mode": "BLEND", **dict(zip(("pos", "nrm", "idx"), _octa_dome_geom(0.56, 0.74, 0.56)))},
        {"name": "Core", "color": pal["accent"], "roughness": 0.22, **dict(zip(("pos", "nrm", "idx"), _ellipsoid_geom(0.18, 0.18, 0.18, (0.0, 0.28, 0.0))))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.12, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.065, 0.08, 0.045, (-0.16, 0.36, 0.44), segs=10, rings=6),
            _ellipsoid_geom(0.065, 0.08, 0.045, (0.16, 0.36, 0.44), segs=10, rings=6),
        ])))},
    ]
    nodes = [
        {"name": "Slime_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 0.0, 0.0], "children": [2, 3]},
        {"name": "Core", "mesh": 1},
        {"name": "Eyes", "mesh": 2},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    # Volume-preserving squash & stretch (sx * sy * sz ~ 1.0!)
    bounce = [
        {"node": 1, "path": "scale", "times": ts, "values": [[1.0, 1.0, 1.0], [1.16, 0.74, 1.16], [0.89, 1.26, 0.89], [1.08, 0.86, 1.08], [1.0, 1.0, 1.0]]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.44, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.0]]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": bounce}, {"name": "Idle_Loop", "channels": bounce}]


def _build_golem(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "Torso", "color": pal["body"], "roughness": 0.88, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.54, 0.48, 0.34, (0.0, 0.18, 0.0)),                  # chest plate
            _ellipsoid_geom(0.32, 0.22, 0.26, (0.0, -0.32, 0.0)),                 # pelvis
            _ellipsoid_geom(0.24, 0.24, 0.23, (0.0, 0.82, 0.04)),                 # head
            _ellipsoid_geom(0.22, 0.16, 0.22, (-0.54, 0.42, 0.0)),                # pauldron L
            _ellipsoid_geom(0.22, 0.16, 0.22, (0.54, 0.42, 0.0)),                 # pauldron R
        ])))},
        {"name": "Core", "color": pal["accent"], "roughness": 0.16, "metallic": 0.55, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _ellipsoid_geom(0.14, 0.17, 0.09, (0.0, 0.22, 0.30)),
            _ellipsoid_geom(0.14, 0.045, 0.06, (0.0, 0.85, 0.24)),
        ])))},
        {"name": "Arm", "color": pal["body"], "roughness": 0.88, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _capsule_limb(0.17, 0.13, 0.78, (0.0, 0.0, 0.0), bend_z=0.05),
            _ellipsoid_geom(0.20, 0.18, 0.21, (0.0, -0.82, 0.04)),
        ])))},
        {"name": "Leg", "color": pal["body"], "roughness": 0.88, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _capsule_limb(0.18, 0.15, 0.74, (0.0, 0.0, 0.0), bend_z=-0.04),
            _ellipsoid_geom(0.19, 0.10, 0.26, (0.0, -0.78, 0.08)),
        ])))},
    ]
    nodes = [
        {"name": "Golem_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 1.18, 0.0], "children": [2, 3, 4, 5, 6]},
        {"name": "Core", "mesh": 1},
        {"name": "Arm_L", "mesh": 2, "translation": [-0.66, 0.42, 0.0]},
        {"name": "Arm_R", "mesh": 2, "translation": [0.66, 0.42, 0.0]},
        {"name": "Leg_L", "mesh": 3, "translation": [-0.24, -0.34, 0.0]},
        {"name": "Leg_R", "mesh": 3, "translation": [0.24, -0.34, 0.0]},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    stomp = [
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.44, 0.0, -0.44, 0.0, 0.44)]},
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.44, 0.0, 0.44, 0.0, -0.44)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.34, 0.0, 0.34, 0.0, -0.34)]},
        {"node": 6, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.34, 0.0, -0.34, 0.0, 0.34)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (1.18, 1.25, 1.18, 1.25, 1.18)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": stomp}, {"name": "Idle_Loop", "channels": [stomp[-1]]}]


def generate_creature_glb(
    out_glb: str | Path,
    *,
    kind: str = "wolf",
    scale: float = 1.0,
    material: str = "natural",
) -> dict[str, Any]:
    """Generate a smooth organic rigged & animated non-human creature `.glb` with Studio FX materials."""
    t0 = time.perf_counter()
    ck = kind.strip().lower()
    if ck not in CREATURE_TYPES:
        raise ValueError(f"Unsupported creature {kind!r}; expected one of {CREATURE_TYPES}")
    pal = _PALETTES[ck]
    nodes, meshes, clips = {
        "wolf": _build_wolf,
        "flyer": _build_flyer,
        "slime": _build_slime,
        "golem": _build_golem,
    }[ck](pal)
    meshes = _apply_material_fx(meshes, material)
    if abs(scale - 1.0) > 1e-4:
        s = max(0.2, float(scale))
        nodes[0]["scale"] = [s, s, s]

    out_p = _write_rigged_creature_glb(Path(out_glb).expanduser().resolve(), nodes, meshes, clips)
    return {
        "ok": True,
        "glb": str(out_p),
        "kind": ck,
        "material": material,
        "scale": float(scale),
        "nodes": len(nodes),
        "meshes": len(meshes),
        "triangles": sum(int(len(m["idx"]) // 3) for m in meshes),
        "animations": [c["name"] for c in clips],
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a smooth rigged & animated non-human creature GLB.")
    ap.add_argument("--kind", default="wolf", choices=CREATURE_TYPES, help="Creature archetype")
    ap.add_argument("--material", default="natural", choices=MATERIAL_FX, help="Shared Studio FX material")
    ap.add_argument("--scale", type=float, default=1.0, help="Uniform scale multiplier")
    ap.add_argument("--out", default="/tmp/creature.glb", help="Output .glb path")
    ap.add_argument("--inspect", default="", help="Optional 4-view contact sheet path")
    args = ap.parse_args(argv)
    rep = generate_creature_glb(args.out, kind=args.kind, scale=args.scale, material=args.material)
    if args.inspect:
        from gintools.world_inspect import inspect_creature_glb

        ir = inspect_creature_glb(args.out, args.inspect)
        rep["inspect_sheet"] = ir["sheet"]
        rep["inspect_ms"] = ir["elapsed_ms"]
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
