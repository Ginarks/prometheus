"""Interactive Live Terminal 3D Motor & GLB Viewer (`gintools/cli_viewer.py`).

A zero-dependency, pure-Python/NumPy 3D engine that runs **directly inside your terminal**
with real:
  - **Skeletal animation playback (FK + Linear Blend Skinning)** across embedded glTF `animations[]`
  - **Real-time `morphTargets` / Shape Key sliders** (`1..6` keys, `0` reset — live while walking!)
  - **Textured 3-point shaded rendering** (embedded PBR baseColor textures + alpha cutout + normal lighting)
  - **Live color tint palettes** (`c`: original / forest / crimson / midnight / frost / solar)
  - **Auto-detected Kitty Graphics Protocol** (crisp pixel frames in Kitty/Ghostty/WezTerm!) with
    **24-bit ANSI truecolor half-block (`▀`) fallback** for every other terminal!
  - **One-key handoff** to **60 FPS Three.js WebGL (`g`)** or **Blender (`b`)**!

Usage:
    python3 -m gintools.cli_viewer /tmp/assassin_v25_morph.glb
    python3 -m gintools.cli_viewer /tmp/assassin_v25_morph.glb --snapshot /tmp/cli3d_shot.png
    python3 -m gintools.cli_viewer /tmp/assassin_v25_morph.glb --web
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import select
import shutil
import struct
import sys
import tempfile
import termios
import threading
import time
import tty
import webbrowser
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

COLOR_PALETTES: list[tuple[str, tuple[float, float, float]]] = [
    ("original", (1.0, 1.0, 1.0)),
    ("forest", (0.78, 1.06, 0.80)),
    ("crimson", (1.16, 0.72, 0.74)),
    ("midnight", (0.70, 0.80, 1.18)),
    ("frost", (0.82, 1.00, 1.16)),
    ("solar", (1.18, 0.96, 0.66)),
]


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Convert glTF quaternion (x, y, z, w) to 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _trs_to_mat4(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = _quat_to_mat3(r) * s[None, :]
    M[:3, 3] = t
    return M


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    a = q0.astype(np.float32)
    b = q1.astype(np.float32)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + (b - a) * u
        return out / (np.linalg.norm(out) + 1e-8)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * u
    sin_t0 = math.sin(theta_0)
    if abs(sin_t0) < 1e-6:
        return a
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_t0
    s1 = math.sin(theta) / sin_t0
    out = s0 * a + s1 * b
    return out / (np.linalg.norm(out) + 1e-8)


@dataclass
class PrimData:
    name: str
    pos: np.ndarray  # (V, 3) float32
    nrm: np.ndarray  # (V, 3) float32
    uv: np.ndarray | None  # (V, 2) float32
    indices: np.ndarray  # (T, 3) int32
    joints: np.ndarray | None  # (V, 4) int32
    weights: np.ndarray | None  # (V, 4) float32
    morph_deltas: list[np.ndarray]  # list of (V, 3) float32
    morph_names: list[str]
    base_color: np.ndarray  # (3,) float32 [0..1]
    tex_rgb: np.ndarray | None  # (H, W, 3) float32 [0..1]
    tex_alpha: np.ndarray | None  # (H, W) float32 [0..1]
    alpha_cutoff: float = 0.0
    skin_idx: int = -1
    node_idx: int = -1
    sample_verts: np.ndarray | None = None  # optional decimated proxy vertex indices


@dataclass
class AnimChannel:
    node_idx: int
    path: str  # 'translation' | 'rotation' | 'scale'
    times: np.ndarray
    values: np.ndarray
    interp: str


@dataclass
class AnimClip:
    name: str
    duration: float
    channels: list[AnimChannel] = field(default_factory=list)


@dataclass
class SkinData:
    joints: list[int]
    ibm: np.ndarray  # (J, 4, 4) float32


@dataclass
class GLBScene:
    path: Path
    prims: list[PrimData]
    node_parents: list[int]
    node_t: list[np.ndarray]
    node_r: list[np.ndarray]
    node_s: list[np.ndarray]
    node_mat: list[np.ndarray | None]
    skins: list[SkinData]
    clips: list[AnimClip]
    morph_names: list[str]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    center: np.ndarray
    height: float


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a binary GLB: {path}")
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    off = 20 + j_len
    blob = b""
    if off + 8 <= len(raw):
        b_len, b_type = struct.unpack_from("<II", raw, off)
        if b_type == 0x004E4942:
            blob = raw[off + 8 : off + 8 + b_len]
    return doc, blob


def _acc(doc: dict[str, Any], blob: bytes, idx: int) -> np.ndarray:
    a = doc["accessors"][idx]
    dt = np.dtype(_COMP_DTYPE[a["componentType"]])
    nc = _TYPE_COUNT[a["type"]]
    cnt = int(a["count"])
    if "bufferView" in a:
        bv = doc["bufferViews"][a["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or dt.itemsize * nc)
        if stride == dt.itemsize * nc:
            arr = np.frombuffer(blob, dtype=dt, count=cnt * nc, offset=off)
            out = (arr.reshape(cnt, nc) if nc > 1 else arr).copy()
        else:
            out = np.empty((cnt, nc), dtype=dt)
            for i in range(cnt):
                out[i] = np.frombuffer(blob, dtype=dt, count=nc, offset=off + i * stride)
    else:
        out = np.zeros((cnt, nc) if nc > 1 else (cnt,), dtype=dt)
    if "sparse" in a:
        sp = a["sparse"]
        scnt = int(sp["count"])
        ibv = doc["bufferViews"][sp["indices"]["bufferView"]]
        idt = np.dtype(_COMP_DTYPE[sp["indices"]["componentType"]])
        ioff = int(ibv.get("byteOffset", 0)) + int(sp["indices"].get("byteOffset", 0))
        sidx = np.frombuffer(blob, dtype=idt, count=scnt, offset=ioff)
        vbv = doc["bufferViews"][sp["values"]["bufferView"]]
        voff = int(vbv.get("byteOffset", 0)) + int(sp["values"].get("byteOffset", 0))
        sval = np.frombuffer(blob, dtype=dt, count=scnt * nc, offset=voff)
        if nc > 1:
            sval = sval.reshape(scnt, nc)
        out[sidx] = sval
    return out


def _decode_texture(doc: dict[str, Any], blob: bytes, tex_idx: int, max_dim: int = 256) -> tuple[np.ndarray | None, np.ndarray | None]:
    texs = doc.get("textures", [])
    imgs = doc.get("images", [])
    if tex_idx < 0 or tex_idx >= len(texs):
        return None, None
    src_idx = texs[tex_idx].get("source")
    if src_idx is None or src_idx >= len(imgs):
        return None, None
    bvi = imgs[src_idx].get("bufferView")
    if bvi is None:
        return None, None
    bv = doc["bufferViews"][bvi]
    off = int(bv.get("byteOffset", 0))
    ln = int(bv["byteLength"])
    try:
        im = Image.open(io.BytesIO(blob[off : off + ln])).convert("RGBA")
        if max(im.size) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return arr[:, :, :3].copy(), arr[:, :, 3].copy()
    except Exception:
        return None, None


def load_glb_scene(path: str | Path, *, max_tex_dim: int = 256) -> GLBScene:
    """Fast zero-Blender loader for rigged, morphed, textured, animated `.glb` characters."""
    p = Path(path)
    doc, blob = _read_glb(p)
    nodes = doc.get("nodes", [])
    n_nodes = len(nodes)
    parents = [-1] * n_nodes
    node_t: list[np.ndarray] = []
    node_r: list[np.ndarray] = []
    node_s: list[np.ndarray] = []
    node_mat: list[np.ndarray | None] = []
    for i, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parents[ch] = i
        if "matrix" in nd:
            node_mat.append(np.asarray(nd["matrix"], dtype=np.float32).reshape(4, 4).T)
        else:
            node_mat.append(None)
        node_t.append(np.asarray(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32))
        node_r.append(np.asarray(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32))
        node_s.append(np.asarray(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32))

    skins: list[SkinData] = []
    for sk in doc.get("skins", []):
        j_list = list(sk.get("joints", []))
        if "inverseBindMatrices" in sk:
            raw_m = _acc(doc, blob, sk["inverseBindMatrices"]).astype(np.float32)
            # glTF matrices are column-major -> reshape (J, 4, 4) transposed
            ibm = raw_m.reshape(-1, 4, 4).transpose(0, 2, 1).copy()
        else:
            ibm = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], len(j_list), axis=0)
        skins.append(SkinData(joints=j_list, ibm=ibm))

    # Cache decoded textures
    tex_cache: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
    mats = doc.get("materials", [])
    meshes = doc.get("meshes", [])
    prims: list[PrimData] = []
    all_morphs: list[str] = []

    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        mi = int(nd["mesh"])
        m = meshes[mi]
        mname = m.get("name", f"mesh_{mi}")
        if mname.lower() == "icosphere":
            continue
        target_names = list(m.get("extras", {}).get("targetNames", []))
        sk_idx = int(nd.get("skin", -1))
        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _acc(doc, blob, attrs["POSITION"]).astype(np.float32)
            if "NORMAL" in attrs:
                nrm = _acc(doc, blob, attrs["NORMAL"]).astype(np.float32)
            else:
                nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pos), 1))
            uv = _acc(doc, blob, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else None
            if "indices" in prim:
                idx = _acc(doc, blob, prim["indices"]).astype(np.int32).reshape(-1, 3)
            else:
                idx = np.arange((len(pos) // 3) * 3, dtype=np.int32).reshape(-1, 3)
            jts = _acc(doc, blob, attrs["JOINTS_0"]).astype(np.int32) if "JOINTS_0" in attrs else None
            wts = _acc(doc, blob, attrs["WEIGHTS_0"]).astype(np.float32) if "WEIGHTS_0" in attrs else None

            mdeltas: list[np.ndarray] = []
            mnames: list[str] = []
            for ti, targ in enumerate(prim.get("targets", [])):
                if "POSITION" in targ:
                    mdeltas.append(_acc(doc, blob, targ["POSITION"]).astype(np.float32))
                    tn = target_names[ti] if ti < len(target_names) else f"morph_{ti}"
                    mnames.append(tn)
                    if tn not in all_morphs:
                        all_morphs.append(tn)

            bc = np.array([0.76, 0.62, 0.54], dtype=np.float32)
            tex_rgb, tex_a = None, None
            cutoff = 0.0
            mat_i = prim.get("material")
            if mat_i is not None and 0 <= mat_i < len(mats):
                mat = mats[mat_i]
                pbr = mat.get("pbrMetallicRoughness", {})
                if "baseColorFactor" in pbr:
                    bcf = pbr["baseColorFactor"]
                    # Convert linear glTF factor to sRGB approximation for crisp display!
                    bc = np.power(np.clip(np.asarray(bcf[:3], dtype=np.float32), 0.0, 1.0), 1.0 / 2.2)
                if "baseColorTexture" in pbr:
                    t_i = int(pbr["baseColorTexture"]["index"])
                    if t_i not in tex_cache:
                        tex_cache[t_i] = _decode_texture(doc, blob, t_i, max_dim=max_tex_dim)
                    tex_rgb, tex_a = tex_cache[t_i]
                am = mat.get("alphaMode", "OPAQUE")
                is_hair_like = any(k in mname.lower() for k in ("hair", "long01", "brow", "lash", "braid", "bob", "messy", "curly"))
                if am in ("MASK", "BLEND") and is_hair_like:
                    cutoff = float(mat.get("alphaCutoff", 0.16))

            prims.append(
                PrimData(
                    name=mname,
                    pos=pos,
                    nrm=nrm,
                    uv=uv,
                    indices=idx,
                    joints=jts,
                    weights=wts,
                    morph_deltas=mdeltas,
                    morph_names=mnames,
                    base_color=bc,
                    tex_rgb=tex_rgb,
                    tex_alpha=tex_a,
                    alpha_cutoff=cutoff,
                    skin_idx=sk_idx,
                    node_idx=ni,
                )
            )

    clips: list[AnimClip] = []
    for ai, anim in enumerate(doc.get("animations", [])):
        cname = anim.get("name", f"clip_{ai}")
        samplers = anim.get("samplers", [])
        chs: list[AnimChannel] = []
        dur = 0.0
        for ch in anim.get("channels", []):
            targ = ch.get("target", {})
            ni = targ.get("node")
            path_t = targ.get("path", "")
            if ni is None or path_t not in ("translation", "rotation", "scale"):
                continue
            sm = samplers[ch["sampler"]]
            ts = _acc(doc, blob, sm["input"]).astype(np.float32).ravel()
            vs = _acc(doc, blob, sm["output"]).astype(np.float32)
            if len(ts):
                dur = max(dur, float(ts[-1]))
            chs.append(AnimChannel(node_idx=int(ni), path=path_t, times=ts, values=vs, interp=sm.get("interpolation", "LINEAR")))
        clips.append(AnimClip(name=cname, duration=max(dur, 1e-3), channels=chs))

    # Compute rest bounding box
    all_pts = np.concatenate([pr.pos for pr in prims], axis=0) if prims else np.zeros((1, 3), dtype=np.float32)
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    # Better height estimate using core non-weapon meshes if possible
    h = float(max(0.5, bmax[1] - bmin[1]))
    center = 0.5 * (bmin + bmax)
    # Focus camera near torso-to-head vertical center
    center[1] = float(bmin[1]) + 0.50 * h
    return GLBScene(
        path=p,
        prims=prims,
        node_parents=parents,
        node_t=node_t,
        node_r=node_r,
        node_s=node_s,
        node_mat=node_mat,
        skins=skins,
        clips=clips,
        morph_names=all_morphs,
        bbox_min=bmin,
        bbox_max=bmax,
        center=center,
        height=h,
    )


def evaluate_pose(scene: GLBScene, clip_idx: int, t_sec: float) -> list[np.ndarray]:
    """Evaluate forward kinematics returning world 4x4 matrices for every node."""
    n = len(scene.node_parents)
    ts = [v.copy() for v in scene.node_t]
    rs = [v.copy() for v in scene.node_r]
    ss = [v.copy() for v in scene.node_s]
    animated_nodes: set[int] = set()

    if 0 <= clip_idx < len(scene.clips):
        clip = scene.clips[clip_idx]
        t = t_sec % clip.duration if clip.duration > 1e-4 else 0.0
        for ch in clip.channels:
            ni = ch.node_idx
            kt = ch.times
            if len(kt) == 0:
                continue
            animated_nodes.add(ni)
            if t <= kt[0]:
                val = ch.values[0]
            elif t >= kt[-1]:
                val = ch.values[-1]
            else:
                i1 = int(np.searchsorted(kt, t, side="right"))
                i0 = max(0, i1 - 1)
                dt = float(kt[i1] - kt[i0]) or 1.0
                u = (t - float(kt[i0])) / dt
                if ch.interp == "STEP":
                    val = ch.values[i0]
                elif ch.path == "rotation":
                    val = _slerp(ch.values[i0], ch.values[i1], u)
                else:
                    val = ch.values[i0] * (1.0 - u) + ch.values[i1] * u
            if ch.path == "translation":
                ts[ni] = val
            elif ch.path == "rotation":
                rs[ni] = val
            else:
                ss[ni] = val

    # Compute world matrices cleanly in parent-first order (handles arbitrary node ordering!)
    world: list[np.ndarray | None] = [None] * n

    def _get_w(i: int) -> np.ndarray:
        if world[i] is not None:
            return world[i]  # type: ignore[return-value]
        if i not in animated_nodes and scene.node_mat[i] is not None:
            lm = scene.node_mat[i]
        else:
            lm = _trs_to_mat4(ts[i], rs[i], ss[i])
        par = scene.node_parents[i]
        wm = lm if par < 0 else (_get_w(par) @ lm)
        world[i] = wm
        return wm

    return [_get_w(i) for i in range(n)]


def render_frame(
    scene: GLBScene,
    *,
    width: int = 360,
    height: int = 280,
    yaw_deg: float = 0.0,
    pitch_deg: float = 6.0,
    zoom: float = 1.0,
    clip_idx: int = 0,
    t_sec: float = 0.0,
    morph_weights: dict[str, float] | None = None,
    palette_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mode: str = "textured",  # 'textured' | 'clay' | 'wire'
    bg_rgb: tuple[int, int, int] = (24, 30, 38),
    max_tris_budget: int = 42000,
) -> np.ndarray:
    """Fast vectorized CPU 3D renderer: morphTargets -> LBS skinning -> 3-point shaded z-buffer!"""
    morph_weights = morph_weights or {}
    world_mats = evaluate_pose(scene, clip_idx, t_sec)
    # Precompute skin palettes (J, 4, 4)
    skin_palettes: list[np.ndarray] = []
    for sk in scene.skins:
        pal = np.empty((len(sk.joints), 4, 4), dtype=np.float32)
        for ji, jnode in enumerate(sk.joints):
            pal[ji] = world_mats[jnode] @ sk.ibm[ji]
        skin_palettes.append(pal)

    # Build camera view matrix (orbit around scene center; glTF faces +Z!)
    cy = math.radians(yaw_deg)
    cp = math.radians(max(-65.0, min(65.0, pitch_deg)))
    dist = scene.height * 1.65 / max(0.35, zoom)
    cam_pos = scene.center + np.array(
        [
            dist * math.cos(cp) * math.sin(cy),
            dist * math.sin(cp),
            dist * math.cos(cp) * math.cos(cy),
        ],
        dtype=np.float32,
    )
    fwd = scene.center - cam_pos
    fwd /= np.linalg.norm(fwd) + 1e-8
    up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up0)
    rn = np.linalg.norm(right)
    if rn < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right /= rn
    up = np.cross(right, fwd)
    # View rows
    V_rot = np.stack([right, up, -fwd], axis=0)  # (3, 3)

    # Projection scale (perspective ~38° vertical FOV)
    focal = (height * 0.5) / math.tan(math.radians(21.0))
    cx_img = width * 0.5
    cy_img = height * 0.5

    # Lighting directions (view-independent world space!)
    l_key = np.array([0.45, 0.72, 0.52], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([-0.68, 0.25, 0.68], dtype=np.float32)
    l_fill /= np.linalg.norm(l_fill)
    l_rim = np.array([0.15, 0.45, -0.88], dtype=np.float32)
    l_rim /= np.linalg.norm(l_rim)
    tint = np.asarray(palette_rgb, dtype=np.float32)

    # Framebuffer + Z-buffer
    img = np.empty((height, width, 3), dtype=np.float32)
    # Subtle studio gradient backdrop
    grad = np.linspace(1.16, 0.76, height, dtype=np.float32)[:, None, None]
    img[:, :, :] = np.asarray(bg_rgb, dtype=np.float32)[None, None, :] / 255.0 * grad
    zbuf = np.full((height, width), 1e9, dtype=np.float32)

    total_tris = sum(len(pr.indices) for pr in scene.prims) or 1
    stride_global = max(1, int(math.ceil(total_tris / max(4000, max_tris_budget))))

    # Accumulate dense shaded surface samples (barycentric triangle centers + vertices for watertight coverage!)
    xs_all, ys_all, zs_all, cols_all = [], [], [], []
    # Also draw crisp silhouette wireframe lines when mode == 'wire'
    wire_segs = []

    for pr in scene.prims:
        # 1) Real-time morph targets blend in rest space!
        P = pr.pos
        if pr.morph_deltas and morph_weights:
            P = P.copy()
            for mn, md in zip(pr.morph_names, pr.morph_deltas):
                wv = morph_weights.get(mn, 0.0)
                if abs(wv) > 1e-4:
                    P += md * float(wv)
        N = pr.nrm

        # 2) LBS Skinning (vectorized over all vertices!) or node world transform
        if pr.skin_idx >= 0 and pr.joints is not None and pr.weights is not None:
            pal = skin_palettes[pr.skin_idx]
            # Weighted sum of 4 joint matrices -> (V, 4, 4) batched transform
            w = pr.weights
            j = np.clip(pr.joints, 0, len(pal) - 1)
            # Compute P_skinned = sum_k w_k * (pal[j_k] @ [P, 1])
            P4 = np.concatenate([P, np.ones((len(P), 1), dtype=np.float32)], axis=1)
            Pw = np.zeros((len(P), 3), dtype=np.float32)
            Nw = np.zeros((len(P), 3), dtype=np.float32)
            for k in range(4):
                wk = w[:, k : k + 1]
                if float(wk.max()) < 1e-5:
                    continue
                Mk = pal[j[:, k]]
                Pw += wk * np.einsum("vij,vj->vi", Mk[:, :3, :], P4)
                Nw += wk * np.einsum("vij,vj->vi", Mk[:, :3, :3], N)
            nl = np.linalg.norm(Nw, axis=1, keepdims=True)
            Nw = np.where(nl > 1e-6, Nw / np.maximum(nl, 1e-6), N)
        else:
            wm = world_mats[pr.node_idx] if pr.node_idx >= 0 else np.eye(4, dtype=np.float32)
            Pw = P @ wm[:3, :3].T + wm[:3, 3]
            Nw = N @ wm[:3, :3].T
            Nw /= np.linalg.norm(Nw, axis=1, keepdims=True) + 1e-8

        # 3) Per-primitive smart stride: NEVER thin small/medium meshes (pants, cape, sword, hood stay 100% solid!)
        n_f = len(pr.indices)
        if n_f <= 4500:
            F = pr.indices
        else:
            p_stride = max(1, int(math.ceil(n_f / 7000)))
            F = pr.indices[::p_stride]
        if len(F) == 0:
            continue
        p0, p1, p2 = Pw[F[:, 0]], Pw[F[:, 1]], Pw[F[:, 2]]
        tri_c = (p0 + p1 + p2) * (1.0 / 3.0)
        tri_n = (Nw[F[:, 0]] + Nw[F[:, 1]] + Nw[F[:, 2]])
        tri_n /= np.linalg.norm(tri_n, axis=1, keepdims=True) + 1e-8

        # Backface cull slightly relaxed for double-sided capes/hair cards/pants!
        view_dir = cam_pos - tri_c
        vd_n = np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-8
        view_dir /= vd_n
        facing = (tri_n * view_dir).sum(axis=1)
        is_ds = pr.alpha_cutoff > 0.0 or any(k in pr.name.lower() for k in ("cape", "cloak", "hood", "cowl", "pants", "sword", "dagger"))
        if is_ds:
            tri_n = np.where(facing[:, None] < 0.0, -tri_n, tri_n)
            keep = np.ones(len(F), dtype=bool)
        else:
            keep = facing > -0.22

        if not keep.any():
            continue
        p0, p1, p2 = p0[keep], p1[keep], p2[keep]
        tri_c, tri_n, Fk = tri_c[keep], tri_n[keep], F[keep]

        # Color lookup (baseColor texture or clay)
        if mode == "clay":
            albedo = np.tile(np.array([[0.78, 0.70, 0.64]], dtype=np.float32), (len(Fk), 1))
        elif pr.tex_rgb is not None and pr.uv is not None:
            uv_c = (pr.uv[Fk[:, 0]] + pr.uv[Fk[:, 1]] + pr.uv[Fk[:, 2]]) * (1.0 / 3.0)
            th, tw = pr.tex_rgb.shape[:2]
            tx = np.clip((np.mod(uv_c[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
            ty = np.clip((np.mod(uv_c[:, 1], 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
            if pr.alpha_cutoff > 0.0 and pr.tex_alpha is not None:
                vis = pr.tex_alpha[ty, tx] >= pr.alpha_cutoff
                if not vis.any():
                    continue
                p0, p1, p2 = p0[vis], p1[vis], p2[vis]
                tri_c, tri_n = tri_c[vis], tri_n[vis]
                tx, ty = tx[vis], ty[vis]
            albedo = pr.tex_rgb[ty, tx]
        else:
            albedo = np.tile(pr.base_color[None, :], (len(Fk), 1))

        # 3-point studio lighting + subtle specular rim highlight
        nd_k = np.clip(tri_n @ l_key, 0.0, 1.0)
        nd_f = np.clip(tri_n @ l_fill, 0.0, 1.0)
        nd_r = np.clip(tri_n @ l_rim, 0.0, 1.0)
        hemi = 0.5 + 0.5 * tri_n[:, 1]
        lit = (
            (0.24 + 0.14 * hemi)[:, None]
            + nd_k[:, None] * np.array([[0.92, 0.88, 0.82]], dtype=np.float32)
            + nd_f[:, None] * np.array([[0.22, 0.28, 0.38]], dtype=np.float32)
            + (nd_r ** 2.2)[:, None] * np.array([[0.34, 0.40, 0.50]], dtype=np.float32)
        )
        col = np.clip(albedo * lit * tint[None, :], 0.0, 1.0)

        if mode == "wire":
            # Collect sparse crisp wireframe edges
            wf = p0[:: max(1, len(p0) // 1200)]
            w1 = p1[:: max(1, len(p1) // 1200)]
            wire_segs.append((wf, w1))
            continue

        # Dense barycentric surface fill for large triangles (pants, cape, sword, hood!) -> 100% solid!
        if len(p0) <= 5000 and any(k in pr.name.lower() for k in ("pants", "cape", "cloak", "hood", "sword", "dagger", "trouser")):
            pts_list = []
            for a, b, c_w in (
                (0.33, 0.33, 0.34),
                (0.80, 0.10, 0.10),
                (0.10, 0.80, 0.10),
                (0.10, 0.10, 0.80),
                (0.55, 0.35, 0.10),
                (0.35, 0.55, 0.10),
                (0.55, 0.10, 0.35),
                (0.10, 0.55, 0.35),
                (0.35, 0.10, 0.55),
                (0.10, 0.35, 0.55),
                (0.45, 0.45, 0.10),
                (0.45, 0.10, 0.45),
                (0.10, 0.45, 0.45),
                (0.66, 0.17, 0.17),
                (0.17, 0.66, 0.17),
                (0.17, 0.17, 0.66),
            ):
                pts_list.append(p0 * a + p1 * b + p2 * c_w)
            # For extra-huge coarse pants (<=600 tris), fill dense 5x5 barycentric lattice!
            if len(p0) <= 700:
                extra = []
                for iu in range(1, 6):
                    for iv in range(1, 6 - iu + 1):
                        u = iu / 6.5
                        v = iv / 6.5
                        extra.append(p0 * (1.0 - u - v) + p1 * u + p2 * v)
                pts_list.extend(extra)
            pts_all = np.concatenate(pts_list, axis=0)
            cols_rep = np.tile(col, (len(pts_list), 1))
        else:
            pts_list = [tri_c, (tri_c + p0) * 0.5, (tri_c + p1) * 0.5, (tri_c + p2) * 0.5]
            pts_all = np.concatenate(pts_list, axis=0)
            cols_rep = np.tile(col, (4, 1))
        rel = (pts_all - cam_pos) @ V_rot.T
        z_cam = -rel[:, 2]
        ok = z_cam > 0.15
        if not ok.any():
            continue
        rel = rel[ok]
        zc = z_cam[ok]
        sx = (rel[:, 0] / zc * focal + cx_img).astype(np.int32)
        sy = (-rel[:, 1] / zc * focal + cy_img).astype(np.int32)
        in_b = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
        if in_b.any():
            xs_all.append(sx[in_b])
            ys_all.append(sy[in_b])
            zs_all.append(zc[in_b])
            cols_all.append(cols_rep[ok][in_b])

    if mode == "wire":
        for p_a, p_b in wire_segs:
            ra = (p_a - cam_pos) @ V_rot.T
            rb = (p_b - cam_pos) @ V_rot.T
            za, zb = -ra[:, 2], -rb[:, 2]
            ok = (za > 0.15) & (zb > 0.15)
            if not ok.any():
                continue
            xa = ra[ok, 0] / za[ok] * focal + cx_img
            ya = -ra[ok, 1] / za[ok] * focal + cy_img
            xb = rb[ok, 0] / zb[ok] * focal + cx_img
            yb = -rb[ok, 1] / zb[ok] * focal + cy_img
            for s_t in np.linspace(0.0, 1.0, 8, dtype=np.float32):
                px = (xa + (xb - xa) * s_t).astype(np.int32)
                py = (ya + (yb - ya) * s_t).astype(np.int32)
                ib = (px >= 0) & (px < width) & (py >= 0) & (py < height)
                img[py[ib], px[ib]] = np.array([0.38, 0.88, 0.68], dtype=np.float32) * tint
    elif xs_all:
        X = np.concatenate(xs_all)
        Y = np.concatenate(ys_all)
        Z = np.concatenate(zs_all)
        C = np.concatenate(cols_all, axis=0)
        # Painter sort back-to-front + compact 2x2 splat (solid fill, fast ~10+ FPS live!)
        order = np.argsort(-Z)
        X, Y, Z, C = X[order], Y[order], Z[order], C[order]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx = X + dx
            yy = Y + dy
            ib = (xx < width) & (yy < height)
            img[yy[ib], xx[ib]] = C[ib]

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _supports_kitty() -> bool:
    if os.environ.get("KITTY_WINDOW_ID"):
        return True
    term = os.environ.get("TERM", "").lower()
    tp = os.environ.get("TERM_PROGRAM", "").lower()
    return any(k in term or k in tp for k in ("kitty", "ghostty", "wezterm"))


def _emit_kitty_rgb(rgb: np.ndarray) -> str:
    """Emit crisp Kitty Graphics Protocol escape sequence using uncompressed PNG (zero flicker!)."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    chunks = [b64[i : i + 4096] for i in range(0, len(b64), 4096)]
    out = ["\x1b[H"]
    for idx, ch in enumerate(chunks):
        more = 1 if idx < len(chunks) - 1 else 0
        if idx == 0:
            out.append(f"\x1b_Ga=T,f=100,q=2,m={more};{ch}\x1b\\")
        else:
            out.append(f"\x1b_Gm={more};{ch}\x1b\\")
    return "".join(out)


def _emit_ansi_halfblock(rgb: np.ndarray, cols: int = 88) -> str:
    """Fallback 24-bit ANSI truecolor half-block (`▀`) renderer — works in ANY terminal!"""
    h0, w0 = rgb.shape[:2]
    tw = max(24, int(cols))
    th = max(12, int(round(h0 / max(1, w0) * tw)) & ~1)
    small = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
    lines = ["\x1b[H"]
    for y in range(0, th, 2):
        top = small[y]
        bot = small[y + 1] if y + 1 < th else top
        row = [
            f"\x1b[38;2;{int(tr)};{int(tg)};{int(tb)}m\x1b[48;2;{int(br)};{int(bg)};{int(bb)}m▀"
            for (tr, tg, tb), (br, bg, bb) in zip(top, bot)
        ]
        lines.append("".join(row) + "\x1b[0m")
    return "\n".join(lines)


def serve_webgl_companion(glb_path: Path) -> None:
    """Serve a zero-dependency 60 FPS Three.js WebGL GLB studio with live morph/anim/color sliders."""
    glb_p = glb_path.resolve()
    td = Path(tempfile.mkdtemp(prefix="cli3d_web_"))
    shutil.copy2(glb_p, td / "model.glb")
    html = """<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D Live</title>
<style>
body{margin:0;background:#151b22;color:#e8eef5;font-family:system-ui,sans-serif;overflow:hidden}
#hud{position:fixed;top:12px;left:12px;background:rgba(16,21,28,.86);backdrop-filter:blur(8px);padding:12px 14px;border-radius:10px;border:1px solid #2b3644;min-width:230px;font-size:12px;max-height:92vh;overflow:auto}
#hud h3{margin:0 0 8px;font-size:13px;color:#66e0a3}
label{display:flex;justify-content:space-between;align-items:center;margin:5px 0;gap:8px}
input[type=range]{width:120px} select,button{background:#222c38;color:#e8eef5;border:1px solid #39485a;border-radius:6px;padding:4px 7px}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.170.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}</script>
</head><body><div id="hud"><h3>Prometheus 3D Studio</h3><div id="controls">Loading GLB…</div></div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x161c24);
const cam = new THREE.PerspectiveCamera(36, innerWidth/innerHeight, 0.05, 100);
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setSize(innerWidth, innerHeight); renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdce8ff, 0x262930, 1.3));
const key = new THREE.DirectionalLight(0xfff4e6, 2.2); key.position.set(2,4,3); scene.add(key);
const rim = new THREE.DirectionalLight(0x88b4ff, 1.1); rim.position.set(-2,2,-3); scene.add(rim);
const grid = new THREE.GridHelper(4, 16, 0x334155, 0x222c38); scene.add(grid);
let mixer = null, curAction = null; const clock = new THREE.Clock();
new GLTFLoader().load('model.glb', (gltf) => {
  const root = gltf.scene; scene.add(root);
  const box = new THREE.Box3().setFromObject(root); const sz = box.getSize(new THREE.Vector3()); const ctr = box.getCenter(new THREE.Vector3());
  ctl.target.copy(ctr); cam.position.set(ctr.x + sz.y*0.6, ctr.y + sz.y*0.2, ctr.z + sz.y*1.9); ctl.update();
  const ui = document.getElementById('controls'); ui.innerHTML = '';
  if (gltf.animations.length) {
    mixer = new THREE.AnimationMixer(root);
    const sel = document.createElement('select');
    gltf.animations.forEach((a,i)=>{const o=document.createElement('option');o.value=i;o.textContent=a.name;sel.appendChild(o);});
    const play = (i)=>{if(curAction)curAction.stop();curAction=mixer.clipAction(gltf.animations[i]);curAction.play();};
    sel.onchange = ()=>play(+sel.value); play(0);
    const row = document.createElement('label'); row.innerHTML='<span>Clip</span>'; row.appendChild(sel); ui.appendChild(row);
  }
  const morphMeshes = []; const morphNames = new Set();
  root.traverse((o)=>{if(o.isMesh && o.morphTargetDictionary){morphMeshes.push(o); Object.keys(o.morphTargetDictionary).forEach(k=>morphNames.add(k));}});
  morphNames.forEach((name)=>{
    const isCustom = name === 'custom_fit';
    const row = document.createElement('label'); row.innerHTML=`<span>${name}</span>`;
    const r = document.createElement('input'); r.type='range'; r.min=isCustom?'0':'-1'; r.max='1'; r.step='0.05'; r.value='0';
    r.dataset.morph = name;
    r.oninput = ()=>{morphMeshes.forEach(m=>{const idx=m.morphTargetDictionary[name]; if(idx!==undefined) m.morphTargetInfluences[idx]=+r.value;});};
    row.appendChild(r); ui.appendChild(row);
  });
  const hRow = document.createElement('label'); hRow.innerHTML='<span>height</span>';
  const hIn = document.createElement('input'); hIn.type='range'; hIn.min='-1'; hIn.max='1'; hIn.step='0.05'; hIn.value='0';
  hIn.oninput = ()=>{const s=1+0.1*(+hIn.value); root.scale.set(s,s,s);};
  hRow.appendChild(hIn); ui.appendChild(hRow);
  const presets = {default:{},slim:{build:-.85,waist:-.35,thighs:-.45,arms:-.4,height:.15},athletic:{muscle:.7,shoulders:.45,waist:-.45,thighs:.35,calves:.4,arms:.4,height:.2},curvy:{build:.1,chest:.75,waist:-.85,hips:.85,glutes:.7,thighs:.55},muscular:{muscle:1,shoulders:.85,chest:.7,waist:-.35,thighs:.7,calves:.6,arms:.95,height:.25},heavy:{build:1,shoulders:.25,chest:.45,waist:.85,hips:.55,glutes:.35,thighs:.65,calves:.5,arms:.65,height:-.15},pear:{shoulders:-.45,chest:-.3,waist:-.75,hips:1,glutes:.9,thighs:.85,calves:.3},brawler:{build:.75,muscle:.9,shoulders:1,chest:.85,waist:.45,thighs:.75,arms:1,height:-.65}};
  const pRow = document.createElement('div'); pRow.style.cssText='display:flex;flex-wrap:wrap;gap:4px;margin-top:8px';
  Object.entries(presets).forEach(([pn,pv])=>{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{
      ui.querySelectorAll('input[data-morph]').forEach(el=>{const v=pv[el.dataset.morph]||0; el.value=v; el.dispatchEvent(new Event('input'));});
      hIn.value=pv.height||0; hIn.dispatchEvent(new Event('input'));
    }; pRow.appendChild(b);
  });
  ui.appendChild(pRow);
});
addEventListener('resize', ()=>{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
(function loop(){requestAnimationFrame(loop); if(mixer) mixer.update(clock.getDelta()); ctl.update(); renderer.render(scene, cam);})();
</script></body></html>"""
    (td / "index.html").write_text(html)

    class _H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(td), **kw)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}/index.html"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"WebGL 60 FPS live studio: {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)


def _slider_bar(val: float, width: int = 16) -> str:
    v = max(-1.0, min(1.0, val))
    pos = int(round((v + 1.0) * 0.5 * (width - 1)))
    mid = width // 2
    chars = ["─"] * width
    chars[mid] = "┼"
    chars[pos] = "●"
    return "".join(chars)


def _classify_slider_tab(name: str) -> str:
    low = name.lower()
    if low.startswith("hair_") or low in ("bangs_length", "root_lift", "root_opacity", "tip_fade", "hair_gloss"):
        return "hair"
    if low.startswith("face_") or low.startswith("custom_face") or any(
        k in low for k in ("jaw", "chin", "cheek", "nose", "brow", "eye_", "lip_")
    ):
        return "face"
    return "body"


def run_interactive(
    scene: GLBScene,
    *,
    force_ansi: bool = False,
    backend: str = "auto",
    width: int = 640,
    height: int = 480,
) -> None:
    from gintools.region_sliders import REGION_PRESETS, height_slider_to_scale

    use_kitty = (not force_ansi) and _supports_kitty()
    gpu = None
    if backend in ("auto", "gpu"):
        from gintools.gpu_renderer import try_create_gpu_renderer

        gpu = try_create_gpu_renderer(scene, width=width if use_kitty else 220, height=height if use_kitty else 160)
        if backend == "gpu" and gpu is None:
            raise RuntimeError("GPU backend requested (--backend gpu) but headless EGL/OpenGL 3.3 is unavailable")
    backend_lbl = f"GPU:{gpu.gpu_name}" if gpu is not None else "CPU:NumPy"
    out_lbl = "Kitty" if use_kitty else "ANSI"
    yaw, pitch, zoom = 0.0, 5.0, 1.0
    clip_idx = 0
    playing = True
    spin = False
    mode = "textured"
    modes = ("textured", "clay", "wire")
    pal_idx = 0
    preset_names = list(REGION_PRESETS.keys())
    preset_idx = 0
    all_keys = list(scene.morph_names) + ["height"]
    tabs = ("body", "face", "hair", "all")
    tab_idx = 0
    def _tab_keys() -> list[str]:
        tname = tabs[tab_idx]
        if tname == "all":
            return list(all_keys) + ["root_opacity", "hair_gloss"]
        if tname == "hair":
            hk = [k for k in all_keys if _classify_slider_tab(k) == "hair"]
            return hk + ["root_opacity", "hair_gloss"]
        return [k for k in all_keys if _classify_slider_tab(k) == tname] or list(all_keys)

    sel_idx = 0
    morph_w: dict[str, float] = {m: 0.0 for m in scene.morph_names}
    height_val = 0.0
    hair_opacity = 1.0
    hair_gloss = 0.45
    t0 = time.monotonic()
    anim_t = 0.0
    last_t = t0
    fps_smooth = 0.0
    status_msg = ""

    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    sys.stdout.write("\x1b[?25l\x1b[2J")
    sys.stdout.flush()
    try:
        tty.setcbreak(fd)
        while True:
            now = time.monotonic()
            dt = max(1e-4, min(0.15, now - last_t))
            last_t = now
            fps_smooth = (0.8 * fps_smooth + 0.2 * (1.0 / dt)) if fps_smooth > 0 else (1.0 / dt)
            if playing and scene.clips:
                anim_t += dt
            if spin:
                yaw = (yaw + 42.0 * dt) % 360.0

            pal_name, pal_rgb = COLOR_PALETTES[pal_idx]
            h_sc = height_slider_to_scale(height_val)
            rw = width if use_kitty else 220
            rh = height if use_kitty else 160
            slider_keys = _tab_keys()
            sel_idx = sel_idx % max(1, len(slider_keys))
            hair_p = {"opacity": hair_opacity, "gloss": hair_gloss}
            if gpu is not None:
                frame = gpu.render(
                    width=rw,
                    height=rh,
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    zoom=zoom,
                    clip_idx=clip_idx,
                    t_sec=anim_t,
                    morph_weights=morph_w,
                    height_scale=h_sc,
                    palette_rgb=pal_rgb,
                    hair_params=hair_p,
                    mode=mode,
                )
            else:
                frame = render_frame(
                    scene,
                    width=min(rw, 340),
                    height=min(rh, 260),
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    zoom=zoom,
                    clip_idx=clip_idx,
                    t_sec=anim_t,
                    morph_weights=morph_w,
                    palette_rgb=pal_rgb,
                    mode=mode,
                )
            if use_kitty:
                sys.stdout.write(_emit_kitty_rgb(frame))
            else:
                sys.stdout.write(_emit_ansi_halfblock(frame, cols=min(96, shutil.get_terminal_size((96, 30)).columns - 2)))

            clip_nm = scene.clips[clip_idx].name if scene.clips else "static"
            tab_bar = "  ".join(
                (f"\x1b[1;36m[{ti+1}] {tn.upper()}\x1b[0m" if ti == tab_idx else f"[{ti+1}] {tn}")
                for ti, tn in enumerate(tabs)
            )
            hud_lines = [
                f"\n\x1b[K\x1b[1;32m{scene.path.name}\x1b[0m | \x1b[33m{backend_lbl}→{out_lbl}\x1b[0m {fps_smooth:4.1f}fps | clip:\x1b[36m{clip_nm}\x1b[0m | preset:\x1b[35m{preset_names[preset_idx]}\x1b[0m | {mode} | tint:{pal_name} | {'PLAY' if playing else 'PAUSE'} {status_msg}",
                f"\x1b[K{tab_bar}",
            ]
            # Clean 2-column bipolar slider dashboard (-1.0 .. +1.0)
            for r in range(0, len(slider_keys), 2):
                cols_txt = []
                for c in range(2):
                    idx = r + c
                    if idx >= len(slider_keys):
                        continue
                    sk = slider_keys[idx]
                    if sk == "height":
                        val = height_val
                    elif sk == "root_opacity":
                        val = hair_opacity * 2.0 - 1.0
                    elif sk == "hair_gloss":
                        val = hair_gloss * 2.0 - 1.0
                    else:
                        val = morph_w.get(sk, 0.0)
                    mark = "\x1b[1;33m▸" if idx == sel_idx else " "
                    rst = "\x1b[0m" if idx == sel_idx else ""
                    cols_txt.append(f"{mark}{sk:<13s} {val:+.2f} [{_slider_bar(val, 13)}]{rst}")
                hud_lines.append("\x1b[K" + "   ".join(cols_txt))
            hud_lines.append(
                "\x1b[K[1-4] tab  [↑/↓] slider  [←/→] -/+  [a/d] orbit  [w/s] pitch  [+/-] zoom  [p] preset  [Space] play  [Tab] clip  [c] tint  [t] shade  [v] save dna  [0] reset  [g] webGL  [q] quit"
            )
            sys.stdout.write("\n".join(hud_lines))
            sys.stdout.flush()

            rlist, _, _ = select.select([fd], [], [], 0.01)
            if rlist:
                status_msg = ""
                ch = os.read(fd, 8).decode("utf-8", errors="ignore")
                if ch in ("q", "\x1b"):
                    break
                if ch in ("1", "2", "3", "4"):
                    tab_idx = int(ch) - 1
                    sel_idx = 0
                elif ch == "\x1b[A":
                    sel_idx = (sel_idx - 1) % max(1, len(slider_keys))
                elif ch == "\x1b[B":
                    sel_idx = (sel_idx + 1) % max(1, len(slider_keys))
                elif ch in ("\x1b[D", "["):
                    sk = slider_keys[sel_idx]
                    if sk == "height":
                        height_val = round(max(-1.0, height_val - 0.10), 2)
                    elif sk == "root_opacity":
                        hair_opacity = round(max(0.15, hair_opacity - 0.10), 2)
                    elif sk == "hair_gloss":
                        hair_gloss = round(max(0.0, hair_gloss - 0.10), 2)
                    else:
                        lo = 0.0 if sk.startswith("custom_") else -1.0
                        morph_w[sk] = round(max(lo, morph_w[sk] - 0.15), 2)
                elif ch in ("\x1b[C", "]"):
                    sk = slider_keys[sel_idx]
                    if sk == "height":
                        height_val = round(min(1.0, height_val + 0.10), 2)
                    elif sk == "root_opacity":
                        hair_opacity = round(min(1.0, hair_opacity + 0.10), 2)
                    elif sk == "hair_gloss":
                        hair_gloss = round(min(1.0, hair_gloss + 0.10), 2)
                    else:
                        morph_w[sk] = round(min(1.0, morph_w[sk] + 0.15), 2)
                elif ch in ("a", "A"):
                    yaw = (yaw - 14.0) % 360.0
                elif ch in ("d", "D"):
                    yaw = (yaw + 14.0) % 360.0
                elif ch in ("w", "W"):
                    pitch = min(60.0, pitch + 6.0)
                elif ch in ("s", "S"):
                    pitch = max(-45.0, pitch - 6.0)
                elif ch in ("+", "="):
                    zoom = min(3.2, zoom + 0.15)
                elif ch in ("-", "_"):
                    zoom = max(0.45, zoom - 0.15)
                elif ch == " ":
                    playing = not playing
                elif ch in ("\t", "n", "N") and scene.clips:
                    clip_idx = (clip_idx + 1) % len(scene.clips)
                    anim_t = 0.0
                elif ch in ("p", "P"):
                    preset_idx = (preset_idx + 1) % len(preset_names)
                    pv = REGION_PRESETS[preset_names[preset_idx]]
                    for k in morph_w:
                        morph_w[k] = float(pv.get(k, 0.0))
                    height_val = float(pv.get("height", 0.0))
                elif ch in ("c", "C"):
                    pal_idx = (pal_idx + 1) % len(COLOR_PALETTES)
                elif ch in ("t", "T"):
                    mode = modes[(modes.index(mode) + 1) % len(modes)]
                elif ch in ("r", "R"):
                    spin = not spin
                elif ch in ("f", "F"):
                    yaw, pitch, zoom = 0.0, 5.0, 1.0
                elif ch == "0":
                    for k in morph_w:
                        morph_w[k] = 0.0
                    height_val = 0.0
                    preset_idx = 0
                elif ch in ("v", "V"):
                    dna_p = scene.path.with_suffix(".dna.json")
                    dna_p.write_text(json.dumps({"model": str(scene.path), "sliders": morph_w, "height": height_val, "palette": pal_name}, indent=2))
                    status_msg = f"[saved {dna_p.name}]"
                elif ch in ("g", "G"):
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
                    sys.stdout.write("\x1b[?25h\n")
                    serve_webgl_companion(scene.path)
                    return
                elif ch in ("b", "B") and shutil.which("blender"):
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
                    sys.stdout.write("\x1b[?25h\nLaunching Blender…\n")
                    os.execvp("blender", ["blender", "--python-expr", f"import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath={str(scene.path)!r})"])
    finally:
        if gpu is not None:
            gpu.close()
        termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        sys.stdout.write("\x1b[?25h\x1b[0m\n")
        sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive live terminal 3D viewer for GLB models")
    ap.add_argument("glb", help="Path to .glb model")
    ap.add_argument("--snapshot", default="", help="Render single PNG snapshot headlessly and exit")
    ap.add_argument("--yaw", type=float, default=22.0)
    ap.add_argument("--pitch", type=float, default=6.0)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--clip", default="", help="Clip name substring")
    ap.add_argument("--time", type=float, default=0.35)
    ap.add_argument("--morph", default="", help="e.g. waist=-0.8,hips=1.0,chest=0.7")
    ap.add_argument("--preset", default="", help="Apply region preset recipe (default,slim,athletic,curvy,muscular,heavy,stylized,heroic,pear,brawler)")
    ap.add_argument("--height-slider", type=float, default=0.0, help="Uniform root scale slider [-1..+1]")
    ap.add_argument("--palette", default="original")
    ap.add_argument("--mode", default="textured", choices=("textured", "clay", "wire"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--backend", default="auto", choices=("auto", "gpu", "cpu"), help="Default auto: GPU EGL 3.3 -> CPU NumPy fallback")
    ap.add_argument("--ansi", action="store_true", help="Force 24-bit ANSI half-block fallback")
    ap.add_argument("--web", action="store_true", help="Launch 60 FPS Three.js WebGL companion")
    args = ap.parse_args()

    p = Path(args.glb)
    if not p.is_file():
        raise SystemExit(f"GLB not found: {p}")
    if args.web:
        serve_webgl_companion(p)
        return

    t_load = time.perf_counter()
    scene = load_glb_scene(p, max_tex_dim=1024 if args.backend != "cpu" else 256)
    load_ms = (time.perf_counter() - t_load) * 1000.0
    if args.snapshot:
        clip_idx = 0
        if args.clip:
            clip_idx = next((i for i, c in enumerate(scene.clips) if args.clip.lower() in c.name.lower()), 0)
        from gintools.region_sliders import REGION_PRESETS, height_slider_to_scale

        mw: dict[str, float] = {}
        if args.preset and args.preset.lower() in REGION_PRESETS:
            pv = REGION_PRESETS[args.preset.lower()]
            for k, v in pv.items():
                if k != "height":
                    mw[k] = float(v)
            if args.height_slider == 0.0 and "height" in pv:
                args.height_slider = float(pv["height"])
        for kv in args.morph.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                mw[k.strip()] = float(v.strip())
        h_sc = height_slider_to_scale(args.height_slider)
        pal_rgb = dict(COLOR_PALETTES).get(args.palette.lower(), (1.0, 1.0, 1.0))

        gpu = None
        if args.backend in ("auto", "gpu"):
            from gintools.gpu_renderer import try_create_gpu_renderer

            gpu = try_create_gpu_renderer(scene, width=args.width, height=args.height)
            if args.backend == "gpu" and gpu is None:
                raise SystemExit("error: GPU backend unavailable (no headless EGL/OpenGL 3.3)")
        used_backend = f"gpu:{gpu.gpu_name}" if gpu is not None else "cpu:numpy"
        if gpu is not None:
            # Warmup shader compilation once before timing live frame latency!
            _ = gpu.render(yaw_deg=args.yaw, pitch_deg=args.pitch, zoom=args.zoom, clip_idx=clip_idx, t_sec=args.time, morph_weights=mw, height_scale=h_sc, palette_rgb=pal_rgb, mode=args.mode)
            t_r = time.perf_counter()
            rgb = gpu.render(yaw_deg=args.yaw, pitch_deg=args.pitch, zoom=args.zoom, clip_idx=clip_idx, t_sec=args.time, morph_weights=mw, height_scale=h_sc, palette_rgb=pal_rgb, mode=args.mode)
            r_ms = (time.perf_counter() - t_r) * 1000.0
            gpu.close()
        else:
            t_r = time.perf_counter()
            rgb = render_frame(
                scene,
                width=args.width,
                height=args.height,
                yaw_deg=args.yaw,
                pitch_deg=args.pitch,
                zoom=args.zoom,
                clip_idx=clip_idx,
                t_sec=args.time,
                morph_weights=mw,
                palette_rgb=pal_rgb,
                mode=args.mode,
            )
            r_ms = (time.perf_counter() - t_r) * 1000.0
        out = Path(args.snapshot)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(out)
        print(
            json.dumps(
                {
                    "ok": True,
                    "backend": used_backend,
                    "out": str(out),
                    "res": [args.width, args.height],
                    "load_ms": round(load_ms, 1),
                    "render_ms": round(r_ms, 1),
                    "fps_est": round(1000.0 / max(0.1, r_ms), 1),
                    "meshes": len(scene.prims),
                    "clips": [c.name for c in scene.clips],
                    "morphs": scene.morph_names,
                }
            )
        )
        return

    run_interactive(scene, force_ansi=args.ansi, backend=args.backend, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
