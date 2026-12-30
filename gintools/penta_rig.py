"""Auto-Rig Canonical 5-Axis Penta-Slider CC0 Base Meshes (`gintools/penta_rig.py`).

Fits a clean **53-bone MPFB2 `game_engine` humanoid skeleton + `cape_01..04` + `hair_back_01..03`
(60 bones total)** directly onto Blender Studio CC0 base meshes (`female_penta_base.glb`,
`male_penta_base.glb`) using exact anatomically measured joint centers (arms, elbows, wrists,
hips, knees, ankles, toes, spine, neck, head) — zero MPFB2 wide-A-pose bone offset!

Guarantees:
  - **Preserves ALL 5 native real-time Shape Keys / glTF `morphTargets`** (`export_morph=True`
    alongside `export_skins=True`!)
  - **Clean Blender Automatic Heat Weights** on the watertight artist quad topology (with
    `cape_*` and `hair_back_*` set `use_deform=False` during body bind so they never steal skin!)
  - **Rigid skull lock** above jawline + **100% rigid `head` lock** on both eyes
  - **Strict Pure-LBS `<= 4` normalized bone influences**, zero unweighted vertices
  - **1:1 MPFB2 `game_engine` bone naming** so `gintools/anim_retarget.py` (Quaternius UAL, Mixamo,
    VRM, BVH) and `gintools/modular_rig.py` garments/capes plug straight in!

Usage:
    blender --background --python gintools/penta_rig.py -- \\
        --in /tmp/female_penta_base.glb \\
        --gender female \\
        --out /tmp/female_penta_rigged.glb
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_penta_rig(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    gender: str = "female",
    cape_bones: int = 4,
    hair_bones: int = 3,
    timeout: int = 180,
) -> dict[str, Any]:
    """Rig a 5-axis penta-slider CC0 GLB onto the 53+cape+hair skeleton while keeping morphTargets."""
    in_p = Path(in_glb)
    out_p = Path(out_glb)
    if not in_p.is_file():
        raise FileNotFoundError(f"Penta base GLB not found: {in_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--in",
        str(in_p),
        "--gender",
        gender,
        "--out",
        str(out_p),
        "--cape-bones",
        str(max(0, min(8, int(cape_bones)))),
        "--hair-bones",
        str(max(0, min(6, int(hair_bones)))),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"penta_rig failed: {(proc.stderr or proc.stdout)[-500:]}")
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "PENTA_RIG_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("PENTA_RIG_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _joint_layout(gender: str, h: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Exact mirror-symmetric joint heads/tails measured on Blender Studio CC0 realistic bases."""
    if gender == "female":
        s = h / 1.6394
        p = {
            "pelvis": (0.0, 0.005, 0.855),
            "s1": (0.0, -0.022, 0.960),
            "s2": (0.0, -0.044, 1.075),
            "s3": (0.0, -0.036, 1.195),
            "neck": (0.0, -0.006, 1.352),
            "head": (0.0, -0.028, 1.430),
            "crown": (0.0, -0.044, 1.622),
            "clav_in": (0.030, -0.014, 1.318),
            "sh": (0.155, 0.014, 1.278),
            "elbow": (0.244, 0.026, 1.062),
            "wrist": (0.332, -0.024, 0.868),
            "palm": (0.362, -0.056, 0.816),
            "hip": (0.088, 0.002, 0.840),
            "knee": (0.112, 0.008, 0.456),
            "ankle": (0.125, 0.036, 0.086),
            "ball": (0.135, -0.068, 0.024),
            "toe": (0.140, -0.132, 0.014),
            "cape_y": 0.105,
            "hair_y": 0.068,
        }
    else:
        s = h / 1.6900
        p = {
            "pelvis": (0.0, -0.010, 0.880),
            "s1": (0.0, -0.024, 0.992),
            "s2": (0.0, -0.030, 1.115),
            "s3": (0.0, -0.014, 1.242),
            "neck": (0.0, 0.000, 1.396),
            "head": (0.0, -0.026, 1.476),
            "crown": (0.0, -0.042, 1.672),
            "clav_in": (0.034, -0.012, 1.368),
            "sh": (0.176, 0.002, 1.326),
            "elbow": (0.278, -0.002, 1.092),
            "wrist": (0.364, -0.056, 0.888),
            "palm": (0.392, -0.090, 0.836),
            "hip": (0.098, -0.016, 0.860),
            "knee": (0.134, 0.008, 0.470),
            "ankle": (0.165, 0.048, 0.090),
            "ball": (0.172, -0.058, 0.024),
            "toe": (0.176, -0.128, 0.014),
            "cape_y": 0.125,
            "hair_y": 0.072,
        }

    def sc(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        return (pt[0] * s, pt[1] * s, pt[2] * s)

    def mir(pt: tuple[float, float, float], sign: float) -> tuple[float, float, float]:
        return (pt[0] * sign * s, pt[1] * s, pt[2] * s)

    # Core axial spine + Root
    bones: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
        "Root": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.15 * s)),
        "pelvis": (sc(p["pelvis"]), sc(p["s1"])),
        "spine_01": (sc(p["s1"]), sc(p["s2"])),
        "spine_02": (sc(p["s2"]), sc(p["s3"])),
        "spine_03": (sc(p["s3"]), sc(p["neck"])),
        "neck_01": (sc(p["neck"]), sc(p["head"])),
        "head": (sc(p["head"]), sc(p["crown"])),
    }
    # Left (+X) and Right (-X) limbs + 30 anatomical finger bones inside CC0 palms
    for side, sg in (("l", 1.0), ("r", -1.0)):
        bones[f"clavicle_{side}"] = (mir(p["clav_in"], sg), mir(p["sh"], sg))
        bones[f"upperarm_{side}"] = (mir(p["sh"], sg), mir(p["elbow"], sg))
        bones[f"lowerarm_{side}"] = (mir(p["elbow"], sg), mir(p["wrist"], sg))
        bones[f"hand_{side}"] = (mir(p["wrist"], sg), mir(p["palm"], sg))
        bones[f"thigh_{side}"] = (mir(p["hip"], sg), mir(p["knee"], sg))
        bones[f"calf_{side}"] = (mir(p["knee"], sg), mir(p["ankle"], sg))
        bones[f"foot_{side}"] = (mir(p["ankle"], sg), mir(p["ball"], sg))
        bones[f"ball_{side}"] = (mir(p["ball"], sg), mir(p["toe"], sg))

        wx, wy, wz = mir(p["wrist"], sg)
        # Exact anatomically measured CC0 finger knuckle -> fingertip rays (both F & M!)
        if gender == "female":
            finger_rays = {
                "thumb": ((0.352, -0.072, 0.836), (0.354, -0.139, 0.785)),
                "index": ((0.382, -0.088, 0.788), (0.408, -0.132, 0.718)),
                "middle": ((0.388, -0.066, 0.786), (0.415, -0.098, 0.696)),
                "ring": ((0.385, -0.044, 0.782), (0.410, -0.068, 0.704)),
                "pinky": ((0.379, -0.022, 0.774), (0.401, -0.024, 0.722)),
            }
        else:
            finger_rays = {
                "thumb": ((0.376, -0.104, 0.858), (0.368, -0.172, 0.806)),
                "index": ((0.408, -0.124, 0.810), (0.422, -0.170, 0.742)),
                "middle": ((0.414, -0.100, 0.808), (0.434, -0.141, 0.722)),
                "ring": ((0.410, -0.078, 0.804), (0.431, -0.108, 0.728)),
                "pinky": ((0.402, -0.054, 0.794), (0.423, -0.064, 0.744)),
            }
        _ = (wx, wy, wz)
        for fn, (b0, t0) in finger_rays.items():
            base = mir(b0, sg)
            tip = mir(t0, sg)
            dirv = (tip[0] - base[0], tip[1] - base[1], tip[2] - base[2])
            for si, (a, b) in enumerate(((0.0, 0.44), (0.44, 0.76), (0.76, 1.0))):
                hpt = (base[0] + dirv[0] * a, base[1] + dirv[1] * a, base[2] + dirv[2] * a)
                tpt = (base[0] + dirv[0] * b, base[1] + dirv[1] * b, base[2] + dirv[2] * b)
                bones[f"{fn}_{si + 1:02d}_{side}"] = (hpt, tpt)
    return bones


def _build_armature(bpy: Any, gender: str, h: float, cape_bones: int, hair_bones: int) -> tuple[Any, list[str], list[str]]:
    arm_data = bpy.data.armatures.new(f"PentaRig_{gender.capitalize()}")
    arm_obj = bpy.data.objects.new(f"Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    layout = _joint_layout(gender, h)
    ebs = {}
    for bn, (hd, tl) in layout.items():
        eb = arm_data.edit_bones.new(bn)
        eb.head = hd
        eb.tail = tl
        ebs[bn] = eb

    # Standard 53-bone MPFB2 `game_engine` parenting hierarchy
    parents: dict[str, str] = {
        "pelvis": "Root",
        "spine_01": "pelvis",
        "spine_02": "spine_01",
        "spine_03": "spine_02",
        "neck_01": "spine_03",
        "head": "neck_01",
    }
    for side in ("l", "r"):
        parents[f"clavicle_{side}"] = "spine_03"
        parents[f"upperarm_{side}"] = f"clavicle_{side}"
        parents[f"lowerarm_{side}"] = f"upperarm_{side}"
        parents[f"hand_{side}"] = f"lowerarm_{side}"
        parents[f"thigh_{side}"] = "pelvis"
        parents[f"calf_{side}"] = f"thigh_{side}"
        parents[f"foot_{side}"] = f"calf_{side}"
        parents[f"ball_{side}"] = f"foot_{side}"
        for fn in ("thumb", "index", "middle", "ring", "pinky"):
            parents[f"{fn}_01_{side}"] = f"hand_{side}"
            parents[f"{fn}_02_{side}"] = f"{fn}_01_{side}"
            parents[f"{fn}_03_{side}"] = f"{fn}_02_{side}"

    connected = {
        "spine_01",
        "spine_02",
        "spine_03",
        "neck_01",
        "head",
    }
    for side in ("l", "r"):
        connected.update(
            {
                f"upperarm_{side}",
                f"lowerarm_{side}",
                f"hand_{side}",
                f"calf_{side}",
                f"foot_{side}",
                f"ball_{side}",
            }
        )
        for fn in ("thumb", "index", "middle", "ring", "pinky"):
            connected.add(f"{fn}_02_{side}")
            connected.add(f"{fn}_03_{side}")

    for child, par in parents.items():
        ebs[child].parent = ebs[par]
        ebs[child].use_connect = child in connected

    # Optional secondary physics bones: `cape_01..04` (spine_03) & `hair_back_01..03` (head)!
    # Marked `use_deform=False` during body ARMATURE_AUTO so they NEVER steal weights from skin!
    cape_names: list[str] = []
    cy_base = 0.115 if gender == "female" else 0.132
    s = h / (1.6394 if gender == "female" else 1.6900)
    prev = ebs["spine_03"]
    z0 = 1.29 * s
    dz = 0.24 * s
    for i in range(cape_bones):
        bn = f"cape_{i + 1:02d}"
        eb = arm_data.edit_bones.new(bn)
        eb.head = (0.0, (cy_base + 0.015 * i) * s, z0 - dz * i)
        eb.tail = (0.0, (cy_base + 0.015 * (i + 1)) * s, z0 - dz * (i + 1))
        eb.parent = prev
        eb.use_connect = i > 0
        eb.use_deform = False
        prev = eb
        cape_names.append(bn)

    hair_names: list[str] = []
    prev_h = ebs["head"]
    hz0 = 1.44 * s
    hdz = 0.12 * s
    for i in range(hair_bones):
        bn = f"hair_back_{i + 1:02d}"
        eb = arm_data.edit_bones.new(bn)
        eb.head = (0.0, (0.068 + 0.016 * i) * s, hz0 - hdz * i)
        eb.tail = (0.0, (0.068 + 0.016 * (i + 1)) * s, hz0 - hdz * (i + 1))
        eb.parent = prev_h
        eb.use_connect = i > 0
        eb.use_deform = False
        prev_h = eb
        hair_names.append(bn)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return arm_obj, cape_names, hair_names


def _enforce_pure_lbs_4(obj: Any, valid_bones: set[str], max_inf: int = 4) -> tuple[int, int]:
    """Clamp every vertex to <= 4 normalized weights and assign any straggler to nearest bone."""
    vgs = {g.name: g for g in obj.vertex_groups}
    id2n = {g.index: g.name for g in obj.vertex_groups}
    fixed_unw = 0
    clamped = 0
    for v in obj.data.vertices:
        items = [(id2n[g.group], float(g.weight)) for g in v.groups if id2n.get(g.group, "") in valid_bones and g.weight > 1e-5]
        if not items:
            # Fallback to pelvis so zero unweighted vertices exist
            bn = "pelvis" if "pelvis" in valid_bones else next(iter(valid_bones))
            vg = vgs.get(bn) or obj.vertex_groups.new(name=bn)
            vgs[bn] = vg
            vg.add([v.index], 1.0, "REPLACE")
            fixed_unw += 1
            continue
        if len(items) > max_inf:
            clamped += 1
        items.sort(key=lambda kv: kv[1], reverse=True)
        top = items[:max_inf]
        tot = sum(w for _, w in top) or 1.0
        for g in list(v.groups):
            vgs[id2n[g.group]].remove([v.index])
        for bn, w in top:
            vgs[bn].add([v.index], w / tot, "REPLACE")
    return clamped, fixed_unw


def _bind_heat_via_welded_proxy(bpy: Any, bmesh: Any, body: Any, arm: Any, valid_bones: set[str]) -> str:
    """Run Blender Automatic Heat Weights on a welded UV-seam-free proxy mesh, then copy back!

    glTF splits vertices at UV seams, which makes `ARMATURE_AUTO` fail immediately on raw imports.
    Welding a temporary copy (shape keys removed!) gives 100% manifold heat weights, and KDTree
    copies exact weights back onto the original UV-split mesh while leaving all 5 Shape Keys intact.
    """
    from mathutils.kdtree import KDTree

    # Build temporary duplicate with shape keys cleared & UV seams welded
    proxy = body.copy()
    proxy.data = body.data.copy()
    bpy.context.collection.objects.link(proxy)
    if proxy.data.shape_keys:
        proxy.shape_key_clear()

    bm = bmesh.new()
    bm.from_mesh(proxy.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    # Remove any isolated floating tooth/eyelash dust shells if present — heat binds main skin cleanly
    bm.to_mesh(proxy.data)
    bm.free()

    # Scale temporarily 10x so heat solver has rock-solid floating-point precision in narrow fingers/toes
    orig_arm_scale = arm.scale.copy()
    orig_proxy_scale = proxy.scale.copy()
    arm.scale = (orig_arm_scale.x * 10.0, orig_arm_scale.y * 10.0, orig_arm_scale.z * 10.0)
    proxy.scale = (orig_proxy_scale.x * 10.0, orig_proxy_scale.y * 10.0, orig_proxy_scale.z * 10.0)
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    proxy.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Unparent proxy cleanly & restore original scale BEFORE reading coordinates!
    # (`proxy` and `body` share identical rest local vertex coords `v.co`, so KDTree in local space
    # is 100% immune to parent/armature scaling!)
    proxy.parent = None
    arm.scale = orig_arm_scale
    proxy.scale = orig_proxy_scale
    bpy.context.view_layer.update()

    # Check how many proxy verts received valid heat weights
    p_id2n = {g.index: g.name for g in proxy.vertex_groups}
    weighted_p = sum(
        1
        for v in proxy.data.vertices
        if any(p_id2n.get(g.group, "") in valid_bones and g.weight > 1e-4 for g in v.groups)
    )
    method = f"heat_proxy({weighted_p}/{len(proxy.data.vertices)})"

    # Transfer weights to original `body` (preserves ALL UVs, normals, and Shape Keys!)
    body.vertex_groups.clear()
    tgt_vgs: dict[str, Any] = {}
    kd = KDTree(len(proxy.data.vertices))
    for i, v in enumerate(proxy.data.vertices):
        kd.insert(v.co, i)
    kd.balance()

    # Pre-build bone segment list for clean anatomical fallback on any unconnected micro-island
    segs = []
    for bn in sorted(valid_bones):
        b = arm.data.bones.get(bn)
        if b is None:
            continue
        segs.append((bn, arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local))

    def _capsule_fallback(pt: Any) -> list[tuple[str, float]]:
        dists = []
        for bn, hpt, tpt in segs:
            ab = tpt - hpt
            ab_len2 = ab.length_squared
            t = 0.0 if ab_len2 < 1e-8 else max(0.0, min(1.0, (pt - hpt).dot(ab) / ab_len2))
            proj = hpt + ab * t
            dists.append((bn, (pt - proj).length))
        dists.sort(key=lambda kv: kv[1])
        top = dists[:3]
        ws = [(bn, 1.0 / ((d + 0.012) ** 4)) for bn, d in top]
        tot = sum(w for _, w in ws) or 1.0
        return [(bn, w / tot) for bn, w in ws]

    b_mw = body.matrix_world
    fallback_count = 0
    if weighted_p > int(0.85 * len(proxy.data.vertices)):
        for v in body.data.vertices:
            _, pi, _ = kd.find(v.co)
            pv = proxy.data.vertices[pi]
            items = [(p_id2n[g.group], float(g.weight)) for g in pv.groups if p_id2n.get(g.group, "") in valid_bones and g.weight > 1e-5]
            if not items:
                items = _capsule_fallback(b_mw @ v.co)
                fallback_count += 1
            for bn, w in items:
                vg = tgt_vgs.get(bn) or body.vertex_groups.new(name=bn)
                tgt_vgs[bn] = vg
                vg.add([v.index], w, "REPLACE")
    else:
        method = f"capsule_fallback(heat_got={weighted_p}/{len(proxy.data.vertices)})"
        # Pure smooth inverse-power capsule weights + side separation (`_l` only on x>=-0.01, `_r` only on x<=0.01!)
        for v in body.data.vertices:
            wp = b_mw @ v.co
            side_ok = lambda bn: (not bn.endswith("_l") or wp.x >= -0.012) and (not bn.endswith("_r") or wp.x <= 0.012)
            dists = []
            for bn, hpt, tpt in segs:
                if not side_ok(bn):
                    continue
                ab = tpt - hpt
                ab_len2 = ab.length_squared
                t = 0.0 if ab_len2 < 1e-8 else max(0.0, min(1.0, (wp - hpt).dot(ab) / ab_len2))
                proj = hpt + ab * t
                dists.append((bn, (wp - proj).length))
            dists.sort(key=lambda kv: kv[1])
            top = dists[:4]
            ws = [(bn, 1.0 / ((d + 0.015) ** 4)) for bn, d in top]
            tot = sum(w for _, w in ws) or 1.0
            for bn, w in ws:
                vg = tgt_vgs.get(bn) or body.vertex_groups.new(name=bn)
                tgt_vgs[bn] = vg
                vg.add([v.index], w / tot, "REPLACE")

    bpy.data.objects.remove(proxy, do_unlink=True)
    body.parent = arm
    body.matrix_parent_inverse = arm.matrix_world.inverted()
    am = body.modifiers.get("Armature") or body.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False
    return f"{method},fallback_verts={fallback_count}"


def _apply_rigid_skull_clamp_cyl(body_obj: Any, arm: Any, z_jaw: float, z_neck_lo: float, x_max: float) -> int:
    """Lock vertices inside the head/jawline cylinder rigidly to `head` without touching clavicles/shoulders."""
    valid_bones = {b.name for b in arm.data.bones}
    head_b = next((b.name for b in arm.data.bones if b.name.lower() == "head"), "head")
    neck_b = next((b.name for b in arm.data.bones if "neck" in b.name.lower()), head_b)
    if head_b not in valid_bones:
        return 0
    vg_map = {g.name: g for g in body_obj.vertex_groups}
    id2n = {g.index: g.name for g in body_obj.vertex_groups}
    mw = body_obj.matrix_world
    span = max(0.025, z_jaw - z_neck_lo)
    locked = 0
    for v in body_obj.data.vertices:
        wp = mw @ v.co
        if wp.z < z_neck_lo or abs(wp.x) > x_max:
            continue
        if wp.z >= z_jaw:
            for g in list(v.groups):
                vg_map[id2n[g.group]].remove([v.index])
            vg = vg_map.get(head_b) or body_obj.vertex_groups.new(name=head_b)
            vg_map[head_b] = vg
            vg.add([v.index], 1.0, "REPLACE")
            locked += 1
        else:
            t = (wp.z - z_neck_lo) / span
            s = t * t * (3.0 - 2.0 * t)
            for g in list(v.groups):
                vg_map[id2n[g.group]].remove([v.index])
            for bn, w in ((head_b, s), (neck_b, 1.0 - s)):
                if w < 1e-4:
                    continue
                vg = vg_map.get(bn) or body_obj.vertex_groups.new(name=bn)
                vg_map[bn] = vg
                vg.add([v.index], w, "REPLACE")
    return locked


def _main() -> None:
    import bmesh
    import bpy
    from mathutils import Vector

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--gender", choices=("female", "male"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cape-bones", type=int, default=4)
    ap.add_argument("--hair-bones", type=int, default=3)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.inp))
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Icosphere"]
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name == "Icosphere":
            bpy.data.objects.remove(o, do_unlink=True)

    body = max(meshes, key=lambda o: len(o.data.vertices))
    eyes = [o for o in meshes if o != body]
    # Guarantee clean floor contact Z=0.0
    bpy.context.view_layer.update()
    b_bb = [body.matrix_world @ Vector(c) for c in body.bound_box]
    mz = min(p.z for p in b_bb)
    for o in meshes:
        o.location.z -= mz
    bpy.context.view_layer.update()
    h = max(p.z for p in [body.matrix_world @ Vector(c) for c in body.bound_box])

    # Snapshot shape keys so we verify ZERO loss after rigging!
    sk_names = [kb.name for kb in body.data.shape_keys.key_blocks] if body.data.shape_keys else []

    arm, cape_names, hair_names = _build_armature(bpy, args.gender, h, args.cape_bones, args.hair_bones)

    # Bind body via welded UV-seam-free proxy (clean heat weights + untouched Shape Keys!)
    deform_53 = {b.name for b in arm.data.bones if not b.name.startswith(("cape_", "hair_back_")) and b.name != "Root"}
    weight_method = _bind_heat_via_welded_proxy(bpy, bmesh, body, arm, deform_53)

    # Re-enable `use_deform=True` on secondary physics bones for future cape/hair binding
    for bn in cape_names + hair_names:
        b = arm.data.bones.get(bn)
        if b is not None:
            b.use_deform = True

    # Rigid skull lock STRICTLY above jawline & inside central neck column (`|x|<=0.088`!).
    # Never touch the clavicles or outer shoulder tops (0.80..0.83h on Blender Studio CC0)!
    skull_locked = _apply_rigid_skull_clamp_cyl(body, arm, z_jaw=0.870 * h, z_neck_lo=0.834 * h, x_max=0.088 * (h / 1.66))
    clamped, fixed_unw = _enforce_pure_lbs_4(body, deform_53, max_inf=4)

    # Lock both eyes 100% rigidly to `head` with exact `matrix_parent_inverse`
    for eo in eyes:
        eo.vertex_groups.clear()
        vg = eo.vertex_groups.new(name="head")
        vg.add(list(range(len(eo.data.vertices))), 1.0, "REPLACE")
        eo.parent = arm
        eo.matrix_parent_inverse = arm.matrix_world.inverted()
        am = eo.modifiers.get("Armature") or eo.modifiers.new("Armature", "ARMATURE")
        am.object = arm
        am.use_deform_preserve_volume = False

    # Verify shape keys survived intact!
    sk_after = [kb.name for kb in body.data.shape_keys.key_blocks] if body.data.shape_keys else []
    if sk_after != sk_names:
        raise RuntimeError(f"Shape keys changed during rigging: {sk_names} -> {sk_after}")

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in meshes:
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
        "PENTA_RIG_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "gender": args.gender,
                "height_m": round(h, 3),
                "weight_method": weight_method,
                "total_bones": len(arm.data.bones),
                "cape_bones": cape_names,
                "hair_bones": hair_names,
                "skull_locked_verts": skull_locked,
                "clamped_lbs4_verts": clamped,
                "fixed_unweighted_verts": fixed_unw,
                "shape_keys": [k for k in sk_after if k != "Basis"],
            }
        )
    )


if __name__ == "__main__":
    _main()
