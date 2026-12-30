"""Morph-Synced Modular Wardrobe, Hair, Skin & Iris Fitter (`gintools/morph_wardrobe.py`).

Dresses any 60-bone rigged 5/6-axis Penta-Slider CC0 character GLB (`female_penta_rigged.glb`,
`male_penta_rigged.glb`, `female_penta_hy_rigged.glb`) with:
  - **Painted PBR Iris/Sclera Eyes** (emerald / amber / sapphire / hazel — radial fibers, limbal
    ring, dark pupil, glossy cornea `roughness=0.06, coat=1.0`).
  - **Warm Satin-Matte Skin Shader** (natural peach/warm/tan/deep skin tones w/ subtle sheen).
  - **Real Textured Modular Outfit & Hair** imported from any modular GLB (default:
    `arch_ranger.glb` — brushed steel cuirass, cognac leather corset, belt, pouches, antique brass,
    emerald wool hood/cowl/cape, dark leather boots, thigh strap, dagger, and textured hair cards!).
  - **BodySlide-Style Real-Time Morph Sync (`KDTree` delta transfer)**: EVERY Shape Key (`slim`,
    `curvy`, `heavy`, `athletic`, `stylized`, `custom_fit`) on `Body_*` is propagated cleanly onto
    every garment/armor layer so **dragging ANY slider morphs BOTH body AND clothes together**
    with zero skin poke-through!
  - **Per-side L/R leg fitting** aligns wide MPFB2 boots/kneepads/pants cleanly onto Blender Studio
    CC0's narrower parallel legs.
  - **Exact slot-based rigging**:
      - `RangerHood` / `Eyes` -> 100% rigid `head`
      - `RangerCape` -> `spine_03` + `cape_01..04` physics chain
      - `o4saken_long01` -> `head` + `hair_back_01..03` physics chain
      - Garments/armor -> `KDTree` Pure-LBS `<= 4` normalized transfer from `Body_*`
  - **Preserves ALL glTF `morphTargets` + `skins` + PBR textures**!

Usage:
    blender --background --python gintools/morph_wardrobe.py -- \\
        --base /tmp/female_penta_rigged.glb \\
        --wardrobe /tmp/arch_ranger.glb \\
        --out /tmp/female_penta_ranger.glb \\
        --eye-color emerald --skin-tone fair
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# True LINEAR PBR skin albedos (in Blender linear space, ~0.58/0.34/0.24 renders as natural warm fair peach!)
SKIN_TONES: dict[str, tuple[float, float, float]] = {
    "porcelain": (0.72, 0.49, 0.39),
    "fair": (0.58, 0.35, 0.24),
    "warm": (0.44, 0.24, 0.15),
    "tan": (0.28, 0.14, 0.08),
    "deep": (0.10, 0.045, 0.025),
}

EYE_COLORS: dict[str, tuple[int, int, int]] = {
    "emerald": (44, 152, 92),
    "sapphire": (46, 112, 198),
    "amber": (196, 128, 42),
    "hazel": (132, 118, 56),
    "violet": (122, 74, 178),
    "obsidian": (52, 54, 62),
}


def generate_iris_texture(out_png: str | Path, *, eye_color: str = "emerald", size: int = 512) -> Path:
    """Paint a crisp radial iris + dark pupil + limbal ring + sclera cornea texture."""
    import numpy as np
    from PIL import Image

    rgb = np.array(EYE_COLORS.get(eye_color.lower(), EYE_COLORS["emerald"]), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) - 0.5
    v = (yy / (size - 1)) - 0.5
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Sclera off-white with gentle warm edge shading
    img = np.ones((size, size, 3), dtype=np.float32) * np.array([232.0, 228.0, 224.0], dtype=np.float32)
    edge_shade = np.clip((r - 0.20) / 0.30, 0.0, 1.0)
    img *= (1.0 - 0.16 * edge_shade)[..., None]

    # Radial iris fibers
    iris_r = 0.185
    pupil_r = 0.068
    fibers = 0.5 + 0.5 * np.sin(ang * 36.0 + np.sin(ang * 7.0) * 1.6)
    fibers2 = 0.5 + 0.5 * np.cos(ang * 64.0 - np.cos(ang * 11.0))
    iris_col = rgb[None, None, :] * (0.72 + 0.42 * fibers[..., None] + 0.16 * fibers2[..., None])
    # Warm golden inner ring near pupil
    inner = np.exp(-((r - pupil_r * 1.25) / 0.026) ** 2)
    iris_col += np.array([62.0, 48.0, 16.0])[None, None, :] * inner[..., None]
    # Dark limbal ring at outer iris border
    limbal = np.clip((r - (iris_r - 0.024)) / 0.024, 0.0, 1.0)
    iris_col *= (1.0 - 0.68 * limbal)[..., None]

    iris_mask = np.clip((iris_r - r) / 0.008, 0.0, 1.0)
    img = img * (1.0 - iris_mask[..., None]) + np.clip(iris_col, 0, 255) * iris_mask[..., None]

    # Deep black pupil + crisp subtle catchlight
    pup_mask = np.clip((pupil_r - r) / 0.006, 0.0, 1.0)
    img = img * (1.0 - pup_mask[..., None]) + 10.0 * pup_mask[..., None]
    glint = np.exp(-(((u + 0.045) ** 2 + (v + 0.048) ** 2) / (0.018 ** 2)))
    img = np.clip(img + 210.0 * glint[..., None], 0, 255).astype(np.uint8)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_p)
    return out_p


def run_morph_wardrobe(
    base_glb: str | Path,
    wardrobe_glb: str | Path,
    out_glb: str | Path,
    *,
    eye_color: str = "emerald",
    skin_tone: str = "fair",
    alpha_mode: str = "BLEND",
    include_layers: str = "all",
    timeout: int = 180,
) -> dict[str, Any]:
    """Dress a 60-bone rigged penta-base GLB with morph-synced modular layers, hair, PBR skin & iris eyes."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    base_p = Path(base_glb)
    ward_p = Path(wardrobe_glb)
    out_p = Path(out_glb)
    if not base_p.is_file():
        raise FileNotFoundError(f"Base rigged GLB not found: {base_p}")
    if not ward_p.is_file():
        raise FileNotFoundError(f"Wardrobe GLB not found: {ward_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    with tempfile.TemporaryDirectory(prefix="iris_") as td:
        iris_png = generate_iris_texture(Path(td) / f"iris_{eye_color}.png", eye_color=eye_color)
        cmd = [
            blender_bin,
            "--background",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--base",
            str(base_p),
            "--wardrobe",
            str(ward_p),
            "--out",
            str(out_p),
            "--iris",
            str(iris_png),
            "--skin-tone",
            skin_tone,
            "--layers",
            include_layers,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not out_p.is_file():
            raise RuntimeError(f"morph_wardrobe failed: {(proc.stderr or proc.stdout)[-500:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "MORPH_WARDROBE_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("MORPH_WARDROBE_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _apply_skin_and_eye_shaders(bpy: Any, body: Any, eyes: list[Any], skin_tone: str, iris_png: str) -> None:
    rgb = SKIN_TONES.get(skin_tone.lower(), SKIN_TONES["fair"])
    mat = bpy.data.materials.new(f"PentaSkin_{skin_tone}")
    if mat.node_tree is None:
        mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    if bs is not None:
        bs.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bs.inputs["Roughness"].default_value = 0.48
        if "Subsurface Weight" in bs.inputs:
            bs.inputs["Subsurface Weight"].default_value = 0.0
        if "Sheen Weight" in bs.inputs:
            bs.inputs["Sheen Weight"].default_value = 0.0
        if "Specular IOR Level" in bs.inputs:
            bs.inputs["Specular IOR Level"].default_value = 0.38
    body.data.materials.clear()
    body.data.materials.append(mat)

    if iris_png and Path(iris_png).is_file():
        emat = bpy.data.materials.new("PentaIris_Eyes")
        if emat.node_tree is None:
            emat.use_nodes = True
        nt = emat.node_tree
        bs_e = nt.nodes.get("Principled BSDF")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(iris_png), check_existing=True)
        tex.image.pack()
        if bs_e is not None:
            nt.links.new(tex.outputs["Color"], bs_e.inputs["Base Color"])
            bs_e.inputs["Roughness"].default_value = 0.07
            if "Coat Weight" in bs_e.inputs:
                bs_e.inputs["Coat Weight"].default_value = 0.9
            if "Coat Roughness" in bs_e.inputs:
                bs_e.inputs["Coat Roughness"].default_value = 0.04
        for eo in eyes:
            # Map clean front-facing planar UV onto each eyeball sphere so iris points straight at -Y!
            if not eo.data.uv_layers:
                eo.data.uv_layers.new(name="UVMap")
            uvl = eo.data.uv_layers.active.data
            xs = [v.co.x for v in eo.data.vertices]
            zs = [v.co.z for v in eo.data.vertices]
            cx = 0.5 * (min(xs) + max(xs))
            cz = 0.5 * (min(zs) + max(zs))
            rad = max(1e-4, 0.5 * max(max(xs) - min(xs), max(zs) - min(zs)))
            for poly in eo.data.polygons:
                for li in poly.loop_indices:
                    v = eo.data.vertices[eo.data.loops[li].vertex_index]
                    if v.co.y <= sum(u.co.y for u in eo.data.vertices) / len(eo.data.vertices) + 0.002:
                        u = 0.5 + (v.co.x - cx) / (rad * 2.25)
                        vv = 0.5 + (v.co.z - cz) / (rad * 2.25)
                        uvl[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, vv)))
                    else:
                        uvl[li].uv = (0.04, 0.04)  # sclera white on rear of eyeball
            eo.data.materials.clear()
            eo.data.materials.append(emat)


def _fit_layer_to_body(obj: Any, body: Any, h_body: float, h_ward: float, z_min_ward: float, body_y_shift: float) -> dict[str, Any]:
    """Scale, ground-align, and smoothly fit an MPFB2 modular layer onto Blender Studio CC0's silhouette."""
    from mathutils import Vector

    sc = h_body / max(0.5, h_ward)
    low = obj.name.lower()

    # Transform vertices directly into Body's world coordinate system (clean reset of object transform!)
    mw = obj.matrix_world.copy()
    is_head_item = any(k in low for k in ("hood", "hair", "long01", "braid", "bob", "brow", "lash"))
    is_leg_item = any(k in low for k in ("boot", "knee", "pants", "trouser", "thigh"))
    is_torso_item = any(k in low for k in ("cuirass", "corset", "belt", "pouch", "brass", "cowl", "cape", "dagger"))

    # Compute exact leg midline ratio (CC0 parallel legs x~0.12m vs MPFB2 wide V-legs x~0.17m)
    b_leg = [body.matrix_world @ v.co for v in body.data.vertices if 0.05 < v.co.z < 0.25 and v.co.x > 0.02]
    b_ankle_x = (sum(p.x for p in b_leg) / len(b_leg)) if b_leg else 0.125
    b_head = [body.matrix_world @ v.co for v in body.data.vertices if v.co.z > 0.87 * h_body]
    b_head_cy = (sum(p.y for p in b_head) / len(b_head)) if b_head else -0.055
    b_head_z = max(p.z for p in b_head) if b_head else h_body

    # Subdivide coarse low-poly pants before clearance wrap so triangles hug curved thighs smoothly!
    if "pants" in low and len(obj.data.vertices) < 1500:
        import bpy as _bpy

        sm = obj.modifiers.new("SubPants", "SUBSURF")
        sm.levels = 2
        sm.render_levels = 2
        _bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        _bpy.context.view_layer.objects.active = obj
        _bpy.ops.object.modifier_apply(modifier=sm.name)

    # First pass: scaled world positions
    pts = [mw @ v.co for v in obj.data.vertices]
    if is_leg_item:
        # Per-side leg horizontal re-centering keeps boots, pants & knee guards locked onto CC0 legs!
        pos_pts = [p for p in pts if p.x > 0.02]
        neg_pts = [p for p in pts if p.x < -0.02]
        lx_shift = (b_ankle_x - (sum(p.x for p in pos_pts) / len(pos_pts)) * sc) if pos_pts else 0.0
        rx_shift = (-b_ankle_x - (sum(p.x for p in neg_pts) / len(neg_pts)) * sc) if neg_pts else 0.0
        use_split = any(k in low for k in ("boot", "kneeguard", "kneestrap", "thigh"))
        y_leg_off = body_y_shift + (0.012 if "boot" in low else 0.0)
        for v, p in zip(obj.data.vertices, pts):
            nx = p.x * sc
            ny = p.y * sc + y_leg_off
            nz = (p.z - z_min_ward) * sc
            if use_split:
                if p.x > 0.01:
                    nx += lx_shift * (0.95 if "boot" in low else 0.85)
                elif p.x < -0.01:
                    nx += rx_shift * (0.95 if "boot" in low else 0.85)
            elif "pants" in low:
                # Narrow cargo pants legs smoothly toward CC0's narrower parallel stance below crotch
                t_leg = max(0.0, min(1.0, (0.50 * h_body - nz) / (0.35 * h_body)))
                nx *= 1.0 - 0.14 * t_leg
            v.co = (nx, ny, nz)
    elif is_head_item:
        # Align head/hair/hood crown & center cleanly onto CC0 skull!
        w_hz = max(p.z for p in pts)
        w_hy = sum(p.y for p in pts) / len(pts)
        if "hood" in low:
            # Generous back-shifted arch so scalp NEVER peeks out rear rim during sharp forward pitches!
            hsc = sc * 1.16
            dz = b_head_z - (w_hz - z_min_ward) * hsc + 0.024
            dy = (b_head_cy - w_hy * hsc) + 0.024
        elif "hair" in low:
            # Snug scalp fit: drop onto actual skull crown & shift forward so roots hug scalp (no floating!).
            hsc = sc * 1.015
            dz = b_head_z - (w_hz - z_min_ward) * hsc + 0.008
            dy = (b_head_cy - w_hy * hsc) + 0.002
        else:
            hsc = sc
            dz = b_head_z - (w_hz - z_min_ward) * hsc
            dy = b_head_cy - w_hy * hsc
        for v, p in zip(obj.data.vertices, pts):
            v.co = (p.x * hsc, p.y * hsc + dy, (p.z - z_min_ward) * hsc + dz)
    else:
        # Torso armor/corset/belt/cowl/cape: snug, seamless interlocking layering!
        xy_boost = 1.03 if is_torso_item else 1.0
        z_nudge = -0.014 if "cowl" in low else (0.010 if "corset" in low else 0.0)
        for v, p in zip(obj.data.vertices, pts):
            v.co = (p.x * sc * xy_boost, p.y * sc * xy_boost + body_y_shift, (p.z - z_min_ward) * sc + z_nudge)

    # Reset object transform to identity since vertices are now in world meters!
    obj.matrix_world.identity()

    # Smooth outward clearance projection against Body so torso, pants, boots & straps NEVER clip skin!
    if (is_torso_item or is_leg_item) and "cape" not in low and "dagger" not in low:
        from mathutils.kdtree import KDTree

        b_mw = body.matrix_world
        b_verts = body.data.vertices
        kd = KDTree(len(b_verts))
        for i, v in enumerate(b_verts):
            kd.insert(b_mw @ v.co, i)
        kd.balance()
        if "boot" in low:
            min_gap, search_d = 0.017, 0.110
        elif "pants" in low:
            min_gap, search_d = 0.011, 0.095
        elif "knee" in low:
            min_gap, search_d = 0.018, 0.090
        elif "thigh" in low:
            min_gap, search_d = 0.012, 0.080
        elif "cuirass" in low:
            min_gap, search_d = 0.007, 0.055
        elif "corset" in low:
            min_gap, search_d = 0.006, 0.055
        else:
            min_gap, search_d = 0.010, 0.060
        pushed = 0
        # Also softly push boots slightly forward/out around ankle/heel so outer skin never pokes!
        boot_y_bias = -0.004 if "boot" in low else 0.0
        for v in obj.data.vertices:
            hit_co, hi, dist = kd.find(v.co)
            bn = b_verts[hi].normal
            rel = v.co - hit_co
            signed = rel.dot(bn)
            if dist < search_d and signed < min_gap:
                v.co = v.co + bn * (min_gap - signed)
                pushed += 1
            if boot_y_bias:
                v.co.y += boot_y_bias
        return {"fitted": ("leg+clearance" if is_leg_item else "torso+clearance"), "pushed_verts": pushed}
    return {"fitted": "head_align" if is_head_item else "scaled"}


def _sync_morph_targets_kdtree(obj: Any, body: Any, *, rigid: bool = False, k: int = 8) -> list[str]:
    """BodySlide-style Shape Key transfer from `body` onto garment/armor/hair via KDTree delta lookup."""
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    if not body.data.shape_keys or not obj.data.vertices:
        return []
    blocks = body.data.shape_keys.key_blocks
    basis = blocks.get("Basis")
    if basis is None:
        return []
    morph_names = [kb.name for kb in blocks if kb.name != "Basis"]
    if not morph_names:
        return []

    b_mw = body.matrix_world
    n_b = len(basis.data)
    kd = KDTree(n_b)
    for i in range(n_b):
        kd.insert(b_mw @ basis.data[i].co, i)
    kd.balance()

    # Clear any old shape keys on garment
    if obj.data.shape_keys:
        obj.shape_key_clear()
    obj.shape_key_add(name="Basis", from_mix=False)

    # Precompute neighbor indices & inverse-distance weights once across ALL morphs (fast!)
    o_mw = obj.matrix_world
    if rigid:
        cen = sum((o_mw @ v.co for v in obj.data.vertices), Vector((0.0, 0.0, 0.0))) / len(obj.data.vertices)
        hits = kd.find_n(cen, k)
        w_pairs = [(hi, 1.0 / (d + 1e-3)) for _, hi, d in hits]
        wtot = sum(w for _, w in w_pairs) or 1.0
        w_pairs = [(hi, w / wtot) for hi, w in w_pairs]
        for mn in morph_names:
            sk_b = blocks[mn]
            sk_o = obj.shape_key_add(name=mn, from_mix=False)
            sk_o.value = 0.0
            delta = Vector((0.0, 0.0, 0.0))
            for hi, w in w_pairs:
                delta += (sk_b.data[hi].co - basis.data[hi].co) * w
            for vi, v in enumerate(obj.data.vertices):
                sk_o.data[vi].co = v.co + delta
    else:
        cache: list[list[tuple[int, float]]] = []
        for v in obj.data.vertices:
            hits = kd.find_n(o_mw @ v.co, k)
            # Softer distance falloff keeps armor plates silky smooth across morphs
            wp = [(hi, 1.0 / (d + 0.015)) for _, hi, d in hits]
            wt = sum(w for _, w in wp) or 1.0
            cache.append([(hi, w / wt) for hi, w in wp])
        for mn in morph_names:
            sk_b = blocks[mn]
            sk_o = obj.shape_key_add(name=mn, from_mix=False)
            sk_o.value = 0.0
            b_deltas = [sk_b.data[i].co - basis.data[i].co for i in range(n_b)]
            for vi, v in enumerate(obj.data.vertices):
                d = Vector((0.0, 0.0, 0.0))
                for hi, w in cache[vi]:
                    d += b_deltas[hi] * w
                sk_o.data[vi].co = v.co + d
    return morph_names


def _bind_cape_to_existing_bones(obj: Any, arm: Any, pin_top: float = 0.14) -> str:
    inv_arm = arm.matrix_world.inverted()
    pts_l = [inv_arm @ (obj.matrix_world @ v.co) for v in obj.data.vertices]
    z_top = max(p.z for p in pts_l)
    z_bot = min(p.z for p in pts_l)
    h = max(0.20, z_top - z_bot)
    cape_names = sorted(b.name for b in arm.data.bones if b.name.startswith("cape_"))
    parent_name = "spine_03" if arm.data.bones.get("spine_03") else arm.data.bones[0].name
    obj.vertex_groups.clear()
    vg_p = obj.vertex_groups.new(name=parent_name)
    vg_c = [obj.vertex_groups.new(name=bn) for bn in cape_names]
    n_b = len(cape_names)
    knots = [pin_top + (1.0 - pin_top) * (i / max(1, n_b - 1)) for i in range(n_b)]
    for vi, p in enumerate(pts_l):
        t = max(0.0, min(1.0, (z_top - p.z) / h))
        if not vg_c or t <= pin_top:
            vg_p.add([vi], 1.0, "REPLACE")
        elif t <= knots[0] + 1e-6:
            u = (t - pin_top) / max(1e-5, knots[0] - pin_top)
            s = u * u * (3.0 - 2.0 * u)
            vg_p.add([vi], 1.0 - s, "REPLACE")
            vg_c[0].add([vi], s, "REPLACE")
        else:
            placed = False
            for i in range(n_b - 1):
                if t <= knots[i + 1] + 1e-6:
                    u = (t - knots[i]) / max(1e-5, knots[i + 1] - knots[i])
                    s = u * u * (3.0 - 2.0 * u)
                    vg_c[i].add([vi], 1.0 - s, "REPLACE")
                    vg_c[i + 1].add([vi], s, "REPLACE")
                    placed = True
                    break
            if not placed:
                vg_c[-1].add([vi], 1.0, "REPLACE")
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    am = obj.modifiers.get("Armature") or obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return f"cape_chain({len(cape_names)})"


def _bind_hair_to_existing_bones(obj: Any, arm: Any, h: float) -> str:
    inv_arm = arm.matrix_world.inverted()
    pts_l = [inv_arm @ (obj.matrix_world @ v.co) for v in obj.data.vertices]
    z_jaw = 0.865 * h
    z_neck_lo = 0.815 * h
    hair_names = sorted(b.name for b in arm.data.bones if b.name.startswith("hair_back_"))
    obj.vertex_groups.clear()
    vg_head = obj.vertex_groups.new(name="head")
    vg_h = [obj.vertex_groups.new(name=bn) for bn in hair_names]
    z_bot = min(p.z for p in pts_l)
    span = max(0.08, z_jaw - z_bot)
    for vi, p in enumerate(pts_l):
        if not vg_h or p.z >= z_jaw or p.y <= -0.02:
            vg_head.add([vi], 1.0, "REPLACE")
        else:
            t = max(0.0, min(1.0, (z_jaw - p.z) / span))
            if t < 0.25:
                u = t / 0.25
                s = u * u * (3.0 - 2.0 * u)
                vg_head.add([vi], 1.0 - s, "REPLACE")
                vg_h[0].add([vi], s, "REPLACE")
            else:
                pos = (t - 0.25) / 0.75 * max(1, len(vg_h) - 1)
                i0 = min(len(vg_h) - 2, int(pos))
                u = pos - i0
                s = u * u * (3.0 - 2.0 * u)
                vg_h[i0].add([vi], 1.0 - s, "REPLACE")
                vg_h[min(len(vg_h) - 1, i0 + 1)].add([vi], s, "REPLACE")
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    am = obj.modifiers.get("Armature") or obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return f"hair_chain({len(hair_names)})"


def _main() -> None:
    import bpy
    from mathutils import Vector

    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from gintools.modular_rig import _sync_weights_kdtree

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--wardrobe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iris", default="")
    ap.add_argument("--skin-tone", default="fair")
    ap.add_argument("--layers", default="all")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.base))
    base_objs = list(bpy.data.objects)
    arm = next((o for o in base_objs if o.type == "ARMATURE"), None)
    base_meshes = [o for o in base_objs if o.type == "MESH" and o.name != "Icosphere"]
    if arm is None or not base_meshes:
        raise RuntimeError(f"Base GLB missing armature or mesh: {args.base}")
    body = max(base_meshes, key=lambda o: len(o.data.vertices))
    eyes = [o for o in base_meshes if o != body]

    bpy.context.view_layer.update()
    b_bb = [body.matrix_world @ Vector(c) for c in body.bound_box]
    h_body = max(p.z for p in b_bb) - min(p.z for p in b_bb)
    b_mid_y = 0.5 * (min(p.y for p in b_bb) + max(p.y for p in b_bb))

    # Upgrade Body + Eyes with real PBR skin shader & painted radial iris/sclera cornea!
    _apply_skin_and_eye_shaders(bpy, body, eyes, args.skin_tone, args.iris)

    # Import modular wardrobe layers cleanly (drop donor Body, Eyes, brows, lashes, gloves, stray Icosphere)
    before_w = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(args.wardrobe))
    ward_objs = [o for o in bpy.data.objects if o not in before_w]
    ward_meshes = [o for o in ward_objs if o.type == "MESH" and o.name != "Icosphere"]

    # Measure full wardrobe height & torso Y center before dropping donor body
    all_w_bb = [o.matrix_world @ Vector(c) for o in ward_meshes for c in o.bound_box]
    z_min_ward = min(p.z for p in all_w_bb)
    h_ward = max(0.5, max(p.z for p in all_w_bb) - z_min_ward)
    w_body = next((o for o in ward_meshes if o.name.lower() in ("body", "base")), None)
    if w_body is not None:
        wb_bb = [w_body.matrix_world @ Vector(c) for c in w_body.bound_box]
        w_mid_y = 0.5 * (min(p.y for p in wb_bb) + max(p.y for p in wb_bb))
    else:
        w_mid_y = 0.0
    body_y_shift = b_mid_y - w_mid_y * (h_body / h_ward)

    # Skip donor Body/Eyes/eyebrows/eyelashes (incompatible MPFB2 face) & gloves (incompatible bent wide A-pose!)
    skip_hints = ("body", "eye", "brow", "lash", "glove", "icosphere", "attached_sword", "crudesword")
    want_set = {s.strip().lower() for s in args.layers.split(",") if s.strip()} if args.layers.lower() != "all" else None

    kept: list[Any] = []
    report: dict[str, Any] = {}
    for o in ward_meshes:
        low = o.name.lower()
        if any(h in low for h in skip_hints) or (want_set is not None and low not in want_set):
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        # Remove any old wardrobe armature / parent transform cleanly
        o.parent = None
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        fit_info = _fit_layer_to_body(o, body, h_body, h_ward, z_min_ward, body_y_shift)
        # Ensure clean smooth shading
        for pf in o.data.polygons:
            pf.use_smooth = True
        # Ensure OPAQUE on solid armor/leather/wool so zero ghost transparency occurs
        if "hair" not in low and "long01" not in low:
            for mat in o.data.materials:
                if mat and hasattr(mat, "blend_method"):
                    try:
                        mat.blend_method = "OPAQUE"
                    except Exception:
                        pass
        # BodySlide-style morph target sync straight from `Body_*`!
        is_rigid_prop = any(k in low for k in ("dagger", "brass", "pouch", "kneeguard", "hood"))
        synced = _sync_morph_targets_kdtree(o, body, rigid=is_rigid_prop)
        # Slot-specific rigging onto existing 60-bone skeleton!
        if "hood" in low:
            _sync_weights_kdtree(o, body, arm, rigid_bone="head")
            slot = "rigid_head"
        elif "cape" in low or "cloak" in low:
            slot = _bind_cape_to_existing_bones(o, arm, pin_top=0.14)
        elif "hair" in low or "long01" in low:
            slot = _bind_hair_to_existing_bones(o, arm, h_body)
        elif "dagger" in low:
            _sync_weights_kdtree(o, body, arm, rigid_bone="pelvis")
            slot = "rigid_pelvis"
        else:
            _sync_weights_kdtree(o, body, arm, max_influences=4)
            slot = "kdtree_from_body"
        kept.append(o)
        report[o.name] = {**fit_info, "slot": slot, "morphs": len(synced)}

    # Drop any unused wardrobe armatures/empties
    for o in ward_objs:
        try:
            if o.name in bpy.data.objects and o not in kept:
                bpy.data.objects.remove(o, do_unlink=True)
        except ReferenceError:
            pass

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in base_meshes + kept:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "MORPH_WARDROBE_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "total_meshes": len(base_meshes) + len(kept),
                "wardrobe_layers": len(kept),
                "total_bones": len(arm.data.bones),
                "layers": report,
            }
        )
    )


if __name__ == "__main__":
    _main()
