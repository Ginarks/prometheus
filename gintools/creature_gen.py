"""Pure-Python Procedural Rigged Creature Generator (`gintools/creature_gen.py`).

Builds game-ready, **node-rigged & animated** non-human creatures as binary glTF 2.0 `.glb`
(**ZERO Blender required**, **< 20 ms** each!), directly compatible with `scene_compose.py`,
`world_inspect.py`, `gpu_renderer.py`, `cli_viewer.py`, `live_watch`, Godot, and Unity:
  - `wolf`  — stylized quadruped with torso, head/snout/ears, wagging tail & 4-leg diagonal trot clip
  - `flyer` — winged creature/griffin-bird with body, beak/crest, tail fan & flapping wing clip
  - `slime` — translucent-feel dome monster with glowing eyes & squash-and-stretch bounce clip
  - `golem` — heavy stone guardian with crystal core, broad torso, swinging arms & stomp walk clip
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

_PALETTES: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "wolf": {
        "body": (0.44, 0.42, 0.40, 1.0),
        "accent": (0.72, 0.68, 0.62, 1.0),
        "eye": (0.98, 0.78, 0.18, 1.0),
    },
    "flyer": {
        "body": (0.28, 0.44, 0.66, 1.0),
        "accent": (0.86, 0.72, 0.34, 1.0),
        "eye": (0.98, 0.92, 0.25, 1.0),
    },
    "slime": {
        "body": (0.18, 0.84, 0.72, 1.0),
        "accent": (0.08, 0.44, 0.48, 1.0),
        "eye": (0.98, 0.98, 0.98, 1.0),
    },
    "golem": {
        "body": (0.46, 0.48, 0.52, 1.0),
        "accent": (0.26, 0.86, 0.94, 1.0),
        "eye": (0.24, 0.96, 0.98, 1.0),
    },
}


def _box_geom(size: tuple[float, float, float], offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    ox, oy, oz = offset
    verts = np.array([
        [ox - hx, oy - hy, oz - hz], [ox + hx, oy - hy, oz - hz],
        [ox + hx, oy + hy, oz - hz], [ox - hx, oy + hy, oz - hz],
        [ox - hx, oy - hy, oz + hz], [ox + hx, oy - hy, oz + hz],
        [ox + hx, oy + hy, oz + hz], [ox - hx, oy + hy, oz + hz],
    ], dtype=np.float32)
    tris = np.array([
        [4, 5, 6], [4, 6, 7],
        [1, 0, 3], [1, 3, 2],
        [5, 1, 2], [5, 2, 6],
        [0, 4, 7], [0, 7, 3],
        [7, 6, 2], [7, 2, 3],
        [0, 1, 5], [0, 5, 4],
    ], dtype=np.uint32)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    pos = np.stack([v0, v1, v2], axis=1).reshape(-1, 3).astype(np.float32)
    nrm = np.repeat(fn, 3, axis=0).astype(np.float32)
    idx = np.arange(len(tris) * 3, dtype=np.uint32)
    return pos, nrm, idx


def _octa_dome_geom(rx: float, ry: float, rz: float, segs: int = 12, rings: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth faceted dome resting at local Y=0."""
    pts: list[list[float]] = []
    for r in range(rings + 1):
        phi = (math.pi * 0.52) * (r / rings)  # slightly tucked base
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
            a = r * segs + s
            b = r * segs + s2
            c = (r + 1) * segs + s
            d = (r + 1) * segs + s2
            tris.append([a, c, b])
            tris.append([b, c, d])
    # Flat bottom cap
    ctr_i = len(v)
    v = np.concatenate([v, np.array([[0.0, 0.0, 0.0]], dtype=np.float32)], axis=0)
    for s in range(segs):
        s2 = (s + 1) % segs
        tris.append([s, s2, ctr_i])
    t = np.array(tris, dtype=np.uint32)
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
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
        mats.append({
            "name": f"Mat_{ms['name']}",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(ms["color"]),
                "roughnessFactor": float(ms.get("roughness", 0.72)),
                "metallicFactor": float(ms.get("metallic", 0.05)),
            },
        })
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
        {"name": "Torso", "color": pal["body"], **dict(zip(("pos", "nrm", "idx"), _box_geom((0.46, 0.42, 0.96), (0.0, 0.0, 0.0))))},
        {"name": "Head", "color": pal["body"], **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.34, 0.30, 0.36), (0.0, 0.06, 0.14)),
            _box_geom((0.18, 0.16, 0.28), (0.0, -0.02, 0.40)),  # snout
            _box_geom((0.08, 0.18, 0.08), (-0.12, 0.26, 0.10)), # ear L
            _box_geom((0.08, 0.18, 0.08), (0.12, 0.26, 0.10)),  # ear R
        ])))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.2, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.06, 0.05, 0.04), (-0.10, 0.10, 0.32)),
            _box_geom((0.06, 0.05, 0.04), (0.10, 0.10, 0.32)),
        ])))},
        {"name": "Tail", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _box_geom((0.12, 0.12, 0.56), (0.0, -0.05, -0.26))))},
        {"name": "Leg", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.14, 0.52, 0.14), (0.0, -0.26, 0.0)),
            _box_geom((0.16, 0.08, 0.20), (0.0, -0.50, 0.04)),  # paw
        ])))},
    ]
    nodes = [
        {"name": "Wolf_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 0.66, 0.0], "children": [2, 3, 4, 5, 6, 7]},
        {"name": "Head", "mesh": 1, "translation": [0.0, 0.18, 0.44], "children": [8]},
        {"name": "Tail", "mesh": 3, "translation": [0.0, 0.08, -0.46]},
        {"name": "Leg_FL", "mesh": 4, "translation": [-0.18, -0.12, 0.32]},
        {"name": "Leg_FR", "mesh": 4, "translation": [0.18, -0.12, 0.32]},
        {"name": "Leg_BL", "mesh": 4, "translation": [-0.18, -0.12, -0.32]},
        {"name": "Leg_BR", "mesh": 4, "translation": [0.18, -0.12, -0.32]},
        {"name": "Eyes", "mesh": 2},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    walk_ch = [
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.45, 0.0, -0.45, 0.0, 0.45)]},
        {"node": 7, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.45, 0.0, -0.45, 0.0, 0.45)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.45, 0.0, 0.45, 0.0, -0.45)]},
        {"node": 6, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.45, 0.0, 0.45, 0.0, -0.45)]},
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((0, 1, 0), a) for a in (0.35, 0.0, -0.35, 0.0, 0.35)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (0.66, 0.72, 0.66, 0.72, 0.66)]},
    ]
    idle_ch = [
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((0, 1, 0), a) for a in (0.28, 0.0, -0.28, 0.0, 0.28)]},
        {"node": 2, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.0, 0.08, 0.0, -0.05, 0.0)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": walk_ch}, {"name": "Idle_Loop", "channels": idle_ch}]


def _build_flyer(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "Body", "color": pal["body"], **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.36, 0.30, 0.78), (0.0, 0.0, 0.0)),
            _box_geom((0.26, 0.24, 0.30), (0.0, 0.16, 0.44)),  # head
            _box_geom((0.46, 0.06, 0.42), (0.0, 0.02, -0.56)), # tail fan
        ])))},
        {"name": "Beak", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.12, 0.10, 0.28), (0.0, 0.14, 0.68)),
            _box_geom((0.08, 0.16, 0.14), (0.0, 0.32, 0.36)),  # crest
        ])))},
        {"name": "WingL", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _box_geom((1.05, 0.06, 0.48), (-0.54, 0.0, -0.04))))},
        {"name": "WingR", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _box_geom((1.05, 0.06, 0.48), (0.54, 0.0, -0.04))))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.2, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.05, 0.05, 0.05), (-0.13, 0.20, 0.50)),
            _box_geom((0.05, 0.05, 0.05), (0.13, 0.20, 0.50)),
        ])))},
    ]
    nodes = [
        {"name": "Flyer_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 1.35, 0.0], "children": [2, 3, 4, 5]},
        {"name": "Beak", "mesh": 1},
        {"name": "Eyes", "mesh": 4},
        {"name": "Wing_L", "mesh": 2, "translation": [-0.16, 0.10, 0.06]},
        {"name": "Wing_R", "mesh": 3, "translation": [0.16, 0.10, 0.06]},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    flap = [
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((0, 0, 1), a) for a in (-0.65, 0.0, 0.65, 0.0, -0.65)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((0, 0, 1), a) for a in (0.65, 0.0, -0.65, 0.0, 0.65)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (1.35, 1.48, 1.60, 1.48, 1.35)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": flap}, {"name": "Idle_Loop", "channels": flap}]


def _build_slime(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "SlimeBody", "color": pal["body"], "roughness": 0.15, "metallic": 0.05, **dict(zip(("pos", "nrm", "idx"), _octa_dome_geom(0.55, 0.72, 0.55)))},
        {"name": "Core", "color": pal["accent"], **dict(zip(("pos", "nrm", "idx"), _box_geom((0.26, 0.26, 0.26), (0.0, 0.28, 0.0))))},
        {"name": "Eyes", "color": pal["eye"], "roughness": 0.15, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.10, 0.12, 0.08), (-0.16, 0.36, 0.44)),
            _box_geom((0.10, 0.12, 0.08), (0.16, 0.36, 0.44)),
        ])))},
    ]
    nodes = [
        {"name": "Slime_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 0.0, 0.0], "children": [2, 3]},
        {"name": "Core", "mesh": 1},
        {"name": "Eyes", "mesh": 2},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    bounce = [
        {"node": 1, "path": "scale", "times": ts, "values": [[1.0, 1.0, 1.0], [1.18, 0.76, 1.18], [0.88, 1.26, 0.88], [1.08, 0.88, 1.08], [1.0, 1.0, 1.0]]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.42, 0.0], [0.0, 0.08, 0.0], [0.0, 0.0, 0.0]]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": bounce}, {"name": "Idle_Loop", "channels": bounce}]


def _build_golem(pal: dict[str, tuple[float, float, float, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meshes = [
        {"name": "Torso", "color": pal["body"], "roughness": 0.9, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.96, 0.88, 0.56), (0.0, 0.16, 0.0)),
            _box_geom((0.56, 0.34, 0.44), (0.0, -0.34, 0.0)),  # pelvis
            _box_geom((0.46, 0.42, 0.44), (0.0, 0.82, 0.04)),  # head
        ])))},
        {"name": "Core", "color": pal["accent"], "roughness": 0.2, "metallic": 0.45, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.26, 0.32, 0.14), (0.0, 0.22, 0.28)),
            _box_geom((0.24, 0.08, 0.08), (0.0, 0.86, 0.26)),  # visor
        ])))},
        {"name": "Arm", "color": pal["body"], "roughness": 0.9, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.34, 0.92, 0.34), (0.0, -0.44, 0.0)),
            _box_geom((0.40, 0.36, 0.40), (0.0, -0.88, 0.04)),  # fist
        ])))},
        {"name": "Leg", "color": pal["body"], "roughness": 0.9, **dict(zip(("pos", "nrm", "idx"), _merge_parts([
            _box_geom((0.34, 0.78, 0.38), (0.0, -0.40, 0.0)),
            _box_geom((0.38, 0.16, 0.50), (0.0, -0.78, 0.08)),  # foot
        ])))},
    ]
    nodes = [
        {"name": "Golem_Root", "children": [1]},
        {"name": "Body", "mesh": 0, "translation": [0.0, 1.18, 0.0], "children": [2, 3, 4, 5, 6]},
        {"name": "Core", "mesh": 1},
        {"name": "Arm_L", "mesh": 2, "translation": [-0.66, 0.44, 0.0]},
        {"name": "Arm_R", "mesh": 2, "translation": [0.66, 0.44, 0.0]},
        {"name": "Leg_L", "mesh": 3, "translation": [-0.24, -0.34, 0.0]},
        {"name": "Leg_R", "mesh": 3, "translation": [0.24, -0.34, 0.0]},
    ]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    stomp = [
        {"node": 3, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.42, 0.0, -0.42, 0.0, 0.42)]},
        {"node": 4, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.42, 0.0, 0.42, 0.0, -0.42)]},
        {"node": 5, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (-0.32, 0.0, 0.32, 0.0, -0.32)]},
        {"node": 6, "path": "rotation", "times": ts, "values": [_axis_quat((1, 0, 0), a) for a in (0.32, 0.0, -0.32, 0.0, 0.32)]},
        {"node": 1, "path": "translation", "times": ts, "values": [[0.0, y, 0.0] for y in (1.18, 1.24, 1.18, 1.24, 1.18)]},
    ]
    return nodes, meshes, [{"name": "Walk_Loop", "channels": stomp}, {"name": "Idle_Loop", "channels": [stomp[-1]]}]


def generate_creature_glb(
    out_glb: str | Path,
    *,
    kind: str = "wolf",
    scale: float = 1.0,
) -> dict[str, Any]:
    """Generate a rigged & animated procedural non-human creature `.glb`."""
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
    if abs(scale - 1.0) > 1e-4:
        s = max(0.2, float(scale))
        nodes[0]["scale"] = [s, s, s]

    out_p = _write_rigged_creature_glb(Path(out_glb).expanduser().resolve(), nodes, meshes, clips)
    return {
        "ok": True,
        "glb": str(out_p),
        "kind": ck,
        "scale": float(scale),
        "nodes": len(nodes),
        "meshes": len(meshes),
        "animations": [c["name"] for c in clips],
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a rigged & animated non-human creature GLB (zero Blender).")
    ap.add_argument("--kind", default="wolf", choices=CREATURE_TYPES, help="Creature archetype")
    ap.add_argument("--scale", type=float, default=1.0, help="Uniform scale multiplier")
    ap.add_argument("--out", default="/tmp/creature.glb", help="Output .glb path")
    ap.add_argument("--inspect", default="", help="Optional 4-view contact sheet path")
    args = ap.parse_args(argv)
    rep = generate_creature_glb(args.out, kind=args.kind, scale=args.scale)
    if args.inspect:
        from gintools.studio_inspect import inspect_character_glb

        ir = inspect_character_glb(args.out, args.inspect, all_layers=True, run_audit=False)
        rep["inspect_sheet"] = ir["sheet"]
        rep["inspect_ms"] = ir["elapsed_ms"]
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
