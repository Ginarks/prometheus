"""Headless `opensew-2` CAD Pattern-Making & Cloth Draping Bridge (`gintools/cloth_sew.py`).

Uses the vendored GPL-3.0 pure-Python `opensew-2` engine (`assets/vendor/opensew-2/clothing_design`)
inside headless Blender to auto-measure ANY `.glb` character body, draft structured 100%-quad
2D sewing patterns (`t_shirt`, `tank`, `skirt`, `trousers`, `jumpsuit`, `dress`, `jacket`, `hoodie`),
sew/drape them with Blender's native cloth solver, add thickness, and export a clean `.glb` garment layer.

Usage:
    blender --background --python gintools/cloth_sew.py -- \
        --body /tmp/marcus_base.glb --garment tshirt --out /tmp/marcus_sewn_tee.glb --frames 36
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

VENDOR_ROOT = Path("/home/ginarks/.gintools/assets/vendor/opensew-2")


def _ensure_vendor() -> None:
    if not (VENDOR_ROOT / "clothing_design").is_dir():
        raise FileNotFoundError(
            f"opensew-2 not found at {VENDOR_ROOT}. Run:\n"
            f"  git clone --depth 1 https://github.com/MarcelloMorettoni/opensew-2.git {VENDOR_ROOT}"
        )
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))


def _run_in_blender() -> int:
    import bpy

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Headless opensew-2 garment drafting & cloth draping")
    p.add_argument("--body", required=True, help="Input body .glb/.obj path")
    p.add_argument("--garment", default="tshirt", choices=("tshirt", "tank", "skirt", "trousers", "jumpsuit", "dress"))
    p.add_argument("--out", required=True, help="Output sewn garment .glb path")
    p.add_argument("--frames", type=int, default=32, help="Cloth settle frames (default: 32)")
    p.add_argument("--fabric", default="jersey", choices=("tailored", "jersey", "denim", "silk"))
    p.add_argument("--color", default="0.22,0.32,0.46", help="RGB 0..1 base color")
    args = p.parse_args(argv)

    _ensure_vendor()
    import clothing_design
    from clothing_design import avatar, build, library, sim

    clothing_design.register()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    body_p = Path(args.body)
    if body_p.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(body_p))
    else:
        bpy.ops.wm.obj_import(filepath=str(body_p))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh found in {body_p}")
    body = max(meshes, key=lambda o: len(o.data.vertices))
    body.name = "Body"

    prof = avatar.build_profile(body)
    builders = {
        "tshirt": library.preset_tshirt,
        "tank": library.preset_tank,
        "skirt": library.preset_skirt,
        "trousers": library.preset_trousers,
        "jumpsuit": library.preset_jumpsuit,
        "dress": library.preset_dress,
    }
    preset_fn = builders[args.garment]
    bpy.context.scene.cd_props.avatar = body
    sim.make_collidable(body)

    # Draft 2D pattern pieces & arrange around the real measured body
    garment_name = f"Sewn_{args.garment}"
    preset_fn(prof, name=garment_name)
    gobj = build.garment_object(garment_name)
    if gobj is None:
        raise RuntimeError(f"opensew-2 did not create garment object for {args.garment}")

    sim.setup_cloth(gobj, body)
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = max(8, int(args.frames))
    for f in range(1, sc.frame_end + 1):
        sc.frame_set(f)

    sim.bake_shape(gobj)
    sim.weld_seams(gobj)
    sim.add_thickness(gobj, thickness=0.0028)
    sim.add_subdivision(gobj, levels=1)

    rgb = [float(x) for x in args.color.split(",")][:3]
    mat = bpy.data.materials.new(f"Mat_{garment_name}")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    if bs is not None:
        bs.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bs.inputs["Roughness"].default_value = 0.78
    gobj.data.materials.clear()
    gobj.data.materials.append(mat)

    bpy.ops.object.select_all(action="DESELECT")
    gobj.select_set(True)
    bpy.context.view_layer.objects.active = gobj
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
    )
    print("OPENSEW_OK", args.garment, str(out_p), "verts=", len(gobj.data.vertices), "faces=", len(gobj.data.polygons))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
