"""Dynamic Articulated Cape Bone-Chain Rig (`gintools/cape_rig.py`).

Adds a real 4-bone articulated physics chain (`cape_01 -> cape_02 -> cape_03 -> cape_04`,
parented to `spine_03`) directly onto any separate cape/cloak layer inside a rigged character
GLB. Works seamlessly with:
  - Baked procedural billowing/trailing motion in `gintools/rig_animate.py`
  - Real-time engine spring physics (Godot `SpringBoneSimulator3D`, Unity MagicaCloth, Unreal
    KawaiiPhysics/RigidBody, Three.js Verlet chains)
  - Zero arm/leg weight bleed & 100% pinned shoulder/collar seam!

Usage:
    blender --background --python gintools/cape_rig.py -- \\
        --in /tmp/modular_ranger_rigged.glb \\
        --layer RangerCape \\
        --out /tmp/modular_ranger_cape_rigged.glb \\
        --bones 4 --pin-top 0.12
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_cape_rig(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    layer: str = "auto",
    bones: int = 4,
    pin_top: float = 0.12,
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Attach a real articulated `cape_01..N` bone chain to a separate cape mesh inside a rigged GLB."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    in_p = Path(in_glb)
    out_p = Path(out_glb)
    if not in_p.is_file():
        raise FileNotFoundError(f"Input GLB not found: {in_p}")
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
        "--out",
        str(out_p),
        "--layer",
        str(layer),
        "--bones",
        str(max(2, min(8, int(bones)))),
        "--pin-top",
        str(max(0.02, min(0.40, float(pin_top)))),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"cape_rig failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "CAPE_RIG_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("CAPE_RIG_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p)}


def _find_cape_obj(bpy: Any, layer: str) -> Any:
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Icosphere"]
    if layer and layer.lower() != "auto":
        exact = next((o for o in meshes if o.name.lower() == layer.lower()), None)
        if exact is not None:
            return exact
        sub = next((o for o in meshes if layer.lower() in o.name.lower()), None)
        if sub is not None:
            return sub
    for key in ("rangercape", "cape", "cloak", "mantle"):
        hit = next((o for o in meshes if key in o.name.lower()), None)
        if hit is not None:
            return hit
    raise RuntimeError(f"No cape layer found matching '{layer}' in {[o.name for o in meshes]}")


def _main() -> None:
    import bpy
    from mathutils import Vector

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", default="auto")
    ap.add_argument("--bones", type=int, default=4)
    ap.add_argument("--pin-top", type=float, default=0.12)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.inp))

    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError(f"Input GLB has no armature/skeleton: {args.inp}")
    arm = arms[0]
    cape = _find_cape_obj(bpy, args.layer)

    # Measure cape centerline from top (pinned at `spine_03`) down to bottom hem in armature local space
    inv_arm = arm.matrix_world.inverted()
    pts_l = [inv_arm @ (cape.matrix_world @ v.co) for v in cape.data.vertices]
    z_top = max(p.z for p in pts_l)
    z_bot = min(p.z for p in pts_l)
    h = max(0.20, z_top - z_bot)
    n_bones = max(2, min(8, int(args.bones)))

    # Sample mean `(x, y)` spine along cape centerline for each segment joint!
    z_knots = [z_top - h * (i / n_bones) for i in range(n_bones + 1)]
    knots: list[Vector] = []
    for zk in z_knots:
        band = [p for p in pts_l if abs(p.z - zk) <= max(0.06, 0.08 * h)]
        if band:
            cx = sum(p.x for p in band) / len(band)
            cy = sum(p.y for p in band) / len(band)
        else:
            cx, cy = 0.0, (knots[-1].y if knots else 0.14)
        knots.append(Vector((cx, cy, zk)))

    # Add `cape_01 .. cape_N` chain parented to `spine_03` (or closest spine bone)
    parent_name = next((b.name for b in arm.data.bones if b.name.lower() == "spine_03"), "")
    if not parent_name:
        parent_name = next((b.name for b in arm.data.bones if "spine" in b.name.lower()), arm.data.bones[0].name)

    # Remove existing cape_* bones if re-running idempotently
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in list(arm.data.edit_bones):
        if eb.name.startswith("cape_"):
            arm.data.edit_bones.remove(eb)
    parent_eb = arm.data.edit_bones[parent_name]
    cape_names: list[str] = []
    prev_eb = parent_eb
    for i in range(n_bones):
        bn = f"cape_{i + 1:02d}"
        eb = arm.data.edit_bones.new(bn)
        eb.head = knots[i]
        eb.tail = knots[i + 1]
        eb.parent = prev_eb
        eb.use_connect = (i > 0)
        prev_eb = eb
        cape_names.append(bn)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Smooth top-to-bottom pin cascade: ZERO arm/leg pull, 100% pinned shoulder seam!
    cape.vertex_groups.clear()
    vg_parent = cape.vertex_groups.new(name=parent_name)
    vg_chain = [cape.vertex_groups.new(name=bn) for bn in cape_names]

    pin = float(args.pin_top)
    chain_knots = [pin + (1.0 - pin) * (i / max(1, n_bones - 1)) for i in range(n_bones)]
    for vi, p in enumerate(pts_l):
        # Normalized drop from top (0.0) to hem (1.0)
        t = max(0.0, min(1.0, (z_top - p.z) / h))
        if t <= pin:
            vg_parent.add([vi], 1.0, "REPLACE")
        elif t <= chain_knots[0] + 1e-6:
            u = (t - pin) / max(1e-5, chain_knots[0] - pin)
            s = u * u * (3.0 - 2.0 * u)
            vg_parent.add([vi], 1.0 - s, "REPLACE")
            vg_chain[0].add([vi], s, "REPLACE")
        else:
            # Blend smoothly between adjacent `cape_i` and `cape_{i+1}` (strictly <= 2 influences!)
            placed = False
            for i in range(n_bones - 1):
                if t <= chain_knots[i + 1] + 1e-6:
                    u = (t - chain_knots[i]) / max(1e-5, chain_knots[i + 1] - chain_knots[i])
                    s = u * u * (3.0 - 2.0 * u)
                    vg_chain[i].add([vi], 1.0 - s, "REPLACE")
                    vg_chain[i + 1].add([vi], s, "REPLACE")
                    placed = True
                    break
            if not placed:
                vg_chain[-1].add([vi], 1.0, "REPLACE")

    # Keep clean parent + `matrix_parent_inverse` + Pure-LBS Armature modifier
    cape.parent = arm
    cape.matrix_parent_inverse = arm.matrix_world.inverted()
    for m in list(cape.modifiers):
        if m.type == "ARMATURE":
            cape.modifiers.remove(m)
    am = cape.modifiers.new("Armature", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = False

    # Select armature + all real meshes and export cleanly
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    exported = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name != "Icosphere":
            o.select_set(True)
            exported.append(o.name)
    bpy.context.view_layer.objects.active = arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_animations=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "CAPE_RIG_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(out_p),
                "layer": cape.name,
                "cape_verts": len(pts_l),
                "parent_bone": parent_name,
                "cape_bones": cape_names,
                "total_bones": len(arm.data.bones),
                "pin_top": pin,
                "meshes": exported,
            }
        )
    )


if __name__ == "__main__":
    _main()
