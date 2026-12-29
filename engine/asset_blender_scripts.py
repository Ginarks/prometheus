"""Embedded headless Blender scripts and assembly token parser for 3D asset ops."""

from __future__ import annotations

import re
from typing import Any

from engine.fs_ops import resolve_cwd_path

_BLENDER_PROCEDURAL_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
prompt = (argv[0] if len(argv) > 0 else "monolith").lower()
out_mesh = Path(argv[1] if len(argv) > 1 else "model.glb")
out_preview = Path(argv[2]) if len(argv) > 2 and argv[2] else None

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection

def make_mat(name, base_color, metallic=0.1, roughness=0.45):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return mat

mat_primary = make_mat("Primary", (0.28, 0.56, 0.85), metallic=0.25, roughness=0.35)
mat_accent = make_mat("Accent", (0.88, 0.62, 0.22), metallic=0.75, roughness=0.25)

objs = []

def add_part(fn, mat=mat_primary, **kwargs):
    fn(**kwargs)
    ob = bpy.context.active_object
    ob.data.materials.append(mat)
    objs.append(ob)
    return ob

if any(k in prompt for k in ("crate", "box", "cube", "chest")):
    base = add_part(bpy.ops.mesh.primitive_cube_add, size=1.6, location=(0, 0, 0.8))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.66, scale=(1.02, 0.14, 1.02), location=(0, 0, 0.8))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.66, scale=(0.14, 1.02, 1.02), location=(0, 0, 0.8))
elif any(k in prompt for k in ("tower", "pillar", "column", "castle")):
    add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=24, radius=0.95, depth=0.35, location=(0, 0, 0.175))
    add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=24, radius=0.68, depth=2.2, location=(0, 0, 1.4))
    add_part(bpy.ops.mesh.primitive_cone_add, mat=mat_accent, vertices=24, radius1=0.92, depth=0.9, location=(0, 0, 2.95))
elif any(k in prompt for k in ("sword", "blade", "dagger")):
    add_part(bpy.ops.mesh.primitive_cylinder_add, mat=mat_accent, vertices=16, radius=0.06, depth=0.55, location=(0, 0, 0.275))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.62, 0.14, 0.08), location=(0, 0, 0.56))
    add_part(bpy.ops.mesh.primitive_cube_add, size=1.0, scale=(0.16, 0.04, 1.65), location=(0, 0, 1.42))
elif any(k in prompt for k in ("wheel", "ring", "torus", "gear")):
    add_part(bpy.ops.mesh.primitive_torus_add, major_radius=0.85, minor_radius=0.22, location=(0, 0, 0.85), rotation=(math.pi / 2, 0, 0))
    add_part(bpy.ops.mesh.primitive_cylinder_add, mat=mat_accent, vertices=16, radius=0.25, depth=0.5, location=(0, 0, 0.85), rotation=(math.pi / 2, 0, 0))
elif any(k in prompt for k in ("table", "desk", "bench")):
    add_part(bpy.ops.mesh.primitive_cube_add, size=1.0, scale=(1.8, 1.1, 0.1), location=(0, 0, 0.9))
    for lx in (-0.75, 0.75):
        for ly in (-0.42, 0.42):
            add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.1, 0.1, 0.9), location=(lx, ly, 0.45))
elif any(k in prompt for k in ("bottle", "vase", "flask", "cup")):
    add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=28, radius=0.55, depth=1.1, location=(0, 0, 0.55))
    add_part(bpy.ops.mesh.primitive_cone_add, vertices=28, radius1=0.55, radius2=0.18, depth=0.45, location=(0, 0, 1.325))
    add_part(bpy.ops.mesh.primitive_cylinder_add, mat=mat_accent, vertices=28, radius=0.21, depth=0.32, location=(0, 0, 1.7))
elif any(k in prompt for k in ("sphere", "orb", "ball")):
    add_part(bpy.ops.mesh.primitive_uv_sphere_add, segments=32, ring_count=16, radius=0.85, location=(0, 0, 0.9))
    add_part(bpy.ops.mesh.primitive_cylinder_add, mat=mat_accent, vertices=24, radius=0.95, depth=0.14, location=(0, 0, 0.07))
elif any(k in prompt for k in ("humanoid", "character", "robot", "android", "cyborg", "knight", "warrior", "soldier", "astronaut", "mannequin", "hero", "avatar", "mech")):
    for sx in (-0.16, 0.16):
        add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.15, 0.28, 0.12), location=(sx, -0.04, 0.06))
        add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=20, radius=0.075, depth=0.44, location=(sx, 0.0, 0.34))
        add_part(bpy.ops.mesh.primitive_uv_sphere_add, mat=mat_accent, segments=16, ring_count=10, radius=0.072, location=(sx, 0.0, 0.56))
        add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=20, radius=0.09, depth=0.42, location=(sx, 0.0, 0.77))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.40, 0.24, 0.18), location=(0.0, 0.0, 1.04))
    add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=24, radius=0.19, depth=0.38, location=(0.0, 0.0, 1.31))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.46, 0.28, 0.22), location=(0.0, 0.0, 1.46))
    for sx, ang in ((-1.0, 0.58), (1.0, -0.58)):
        add_part(bpy.ops.mesh.primitive_uv_sphere_add, mat=mat_accent, segments=16, ring_count=10, radius=0.085, location=(sx * 0.29, 0.0, 1.48))
        add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=16, radius=0.065, depth=0.36, location=(sx * 0.40, 0.0, 1.34), rotation=(0.0, ang, 0.0))
        add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=16, radius=0.056, depth=0.34, location=(sx * 0.56, 0.0, 1.08), rotation=(0.0, ang, 0.0))
        add_part(bpy.ops.mesh.primitive_uv_sphere_add, mat=mat_accent, segments=14, ring_count=10, radius=0.065, location=(sx * 0.66, 0.0, 0.90))
    add_part(bpy.ops.mesh.primitive_cylinder_add, vertices=16, radius=0.065, depth=0.12, location=(0.0, 0.0, 1.63))
    add_part(bpy.ops.mesh.primitive_uv_sphere_add, segments=24, ring_count=16, radius=0.145, location=(0.0, 0.0, 1.79))
    add_part(bpy.ops.mesh.primitive_cube_add, mat=mat_accent, size=1.0, scale=(0.18, 0.09, 0.07), location=(0.0, -0.11, 1.81))
else:
    add_part(bpy.ops.mesh.primitive_cylinder_add, mat=mat_accent, vertices=6, radius=0.9, depth=0.22, location=(0, 0, 0.11))
    add_part(bpy.ops.mesh.primitive_cone_add, vertices=6, radius1=0.65, radius2=0.15, depth=1.7, location=(0, 0, 1.07))

bpy.ops.object.select_all(action="DESELECT")
for ob in objs:
    ob.select_set(True)
ext = out_mesh.suffix.lower()
if ext in (".glb", ".gltf"):
    bpy.ops.export_scene.gltf(
        filepath=str(out_mesh),
        export_format="GLB" if ext == ".glb" else "GLTF_SEPARATE",
        use_selection=True,
        export_animations=True,
        export_force_sampling=True,
    )
elif ext == ".stl":
    if hasattr(bpy.ops.wm, "stl_export"):
        bpy.ops.wm.stl_export(filepath=str(out_mesh), export_selected_objects=True)
    else:
        bpy.ops.export_mesh.stl(filepath=str(out_mesh), use_selection=True)
elif ext == ".obj":
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(filepath=str(out_mesh), export_selected_objects=True)
    else:
        bpy.ops.export_scene.obj(filepath=str(out_mesh), use_selection=True)
else:
    bpy.ops.export_scene.gltf(filepath=str(out_mesh), export_format="GLB", use_selection=True)

if out_preview is not None:
    world = bpy.data.worlds.new("World")
    scene.world = world
    if world.use_nodes and world.node_tree.nodes.get("Background"):
        world.node_tree.nodes["Background"].inputs[0].default_value = (0.12, 0.14, 0.18, 1.0)

    def add_light(name, kind, loc, energy):
        ldata = bpy.data.lights.new(name=name, type=kind)
        ldata.energy = energy
        lob = bpy.data.objects.new(name=name, object_data=ldata)
        col.objects.link(lob)
        lob.location = loc

    add_light("Key", "AREA", (4.0, -3.5, 4.5), 400.0)
    add_light("Fill", "AREA", (-4.0, -2.0, 2.5), 140.0)
    add_light("Rim", "POINT", (0.0, 4.5, 3.5), 220.0)

    min_v = Vector((min(ob.bound_box[i][0] + ob.location.x for ob in objs for i in range(8)),
                    min(ob.bound_box[i][1] + ob.location.y for ob in objs for i in range(8)),
                    min(ob.bound_box[i][2] + ob.location.z for ob in objs for i in range(8))))
    max_v = Vector((max(ob.bound_box[i][0] + ob.location.x for ob in objs for i in range(8)),
                    max(ob.bound_box[i][1] + ob.location.y for ob in objs for i in range(8)),
                    max(ob.bound_box[i][2] + ob.location.z for ob in objs for i in range(8))))
    center = (min_v + max_v) * 0.5
    radius = max(0.8, (max_v - min_v).length * 0.5)

    cam_data = bpy.data.cameras.new("Cam")
    cam_ob = bpy.data.objects.new("Cam", cam_data)
    col.objects.link(cam_ob)
    cam_ob.location = center + Vector((radius * 2.1, -radius * 2.1, radius * 1.45))
    direction = center - cam_ob.location
    cam_ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_ob

    avail = {item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH", "CYCLES"):
        if cand in avail:
            scene.render.engine = cand
            break
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_preview)
    bpy.ops.render.render(write_still=True)
"""

_BLENDER_PREVIEW_SCRIPT = r"""
import sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
mesh_in = Path(argv[0])
out_preview = Path(argv[1])

bpy.ops.wm.read_factory_settings(use_empty=True)
ext = mesh_in.suffix.lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(mesh_in))
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=str(mesh_in))
elif ext == ".stl":
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(mesh_in))
    else:
        bpy.ops.import_mesh.stl(filepath=str(mesh_in))
else:
    bpy.ops.import_scene.gltf(filepath=str(mesh_in))

scene = bpy.context.scene
col = scene.collection
objs = [ob for ob in scene.objects if ob.type == "MESH"]
if not objs:
    raise RuntimeError(f"No mesh objects loaded from {mesh_in}")

world = bpy.data.worlds.new("World")
scene.world = world
if world.use_nodes and world.node_tree.nodes.get("Background"):
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.14, 0.16, 0.20, 1.0)

def add_light(name, kind, loc, energy):
    ldata = bpy.data.lights.new(name=name, type=kind)
    ldata.energy = energy
    lob = bpy.data.objects.new(name=name, object_data=ldata)
    col.objects.link(lob)
    lob.location = loc

corners = [ob.matrix_world @ Vector(b) for ob in objs for b in ob.bound_box]
min_v = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
max_v = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
center = (min_v + max_v) * 0.5
ext = max_v - min_v
radius = max(0.35, ext.length * 0.5)
# Tight framing so characters & props fill ~75% of each turnaround quadrant cleanly.
frame_r = max(ext.x, ext.y, ext.z) * 0.56
cam_dist = max(0.85, frame_r * 2.55)

add_light("Key", "AREA", center + Vector((cam_dist * 1.15, -cam_dist * 0.95, cam_dist * 1.1)), 340.0 * max(0.8, frame_r * frame_r))
add_light("Fill", "AREA", center + Vector((-cam_dist * 1.15, -cam_dist * 0.65, cam_dist * 0.65)), 140.0 * max(0.8, frame_r * frame_r))
add_light("Rim", "POINT", center + Vector((0.0, cam_dist * 1.35, cam_dist * 0.95)), 190.0 * max(0.8, frame_r * frame_r))

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 50.0
cam_ob = bpy.data.objects.new("Cam", cam_data)
col.objects.link(cam_ob)
cam_ob.location = center + Vector((0.0, -cam_dist, frame_r * 0.12))
direction = center - cam_ob.location
cam_ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_ob

avail = {item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH", "CYCLES"):
    if cand in avail:
        scene.render.engine = cand
        break
scene.render.resolution_x = 768
scene.render.resolution_y = 768
scene.render.image_settings.file_format = "PNG"

try:
    import os
    import tempfile
    import numpy as np

    angles = (
        ("front", center + Vector((0.0, -cam_dist, frame_r * 0.08))),
        ("right3q", center + Vector((cam_dist * 0.72, -cam_dist * 0.70, frame_r * 0.14))),
        ("back", center + Vector((0.0, cam_dist, frame_r * 0.10))),
        ("left3q", center + Vector((-cam_dist * 0.72, -cam_dist * 0.70, frame_r * 0.14))),
    )
    tile_sz = 384
    sheet_sz = tile_sz * 2
    scene.render.resolution_x = tile_sz
    scene.render.resolution_y = tile_sz
    grid = np.zeros((sheet_sz, sheet_sz, 4), dtype=np.float32)
    offsets = ((tile_sz, 0), (tile_sz, tile_sz), (0, 0), (0, tile_sz))
    with tempfile.TemporaryDirectory(prefix="gin_turn_") as tdir:
        for (tag, pos), (row_off, col_off) in zip(angles, offsets):
            tile_p = Path(tdir) / f"{tag}.png"
            cam_ob.location = pos
            cam_ob.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(tile_p)
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(str(tile_p))
            px = np.asarray(im.pixels, dtype=np.float32).reshape(tile_sz, tile_sz, 4)
            grid[row_off : row_off + tile_sz, col_off : col_off + tile_sz] = px
            bpy.data.images.remove(im)

    sheet = bpy.data.images.new("Turnaround", width=sheet_sz, height=sheet_sz, alpha=True)
    sheet.pixels.foreach_set(grid.ravel())
    sheet.filepath_raw = str(out_preview)
    sheet.file_format = "PNG"
    sheet.save()
except Exception:
    cam_ob.location = center + Vector((cam_dist * 0.65, -cam_dist * 0.75, frame_r * 0.25))
    cam_ob.rotation_euler = (center - cam_ob.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.filepath = str(out_preview)
    bpy.ops.render.render(write_still=True)
"""

_BLENDER_ANIM_GLB_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
in_glb = Path(argv[0])
out_glb = Path(argv[1])
raw_spec = (argv[2] if len(argv) > 2 else "bob").strip().lower() or "bob"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(in_glb))

scene = bpy.context.scene
col = scene.collection
roots = [ob for ob in scene.objects if ob.parent is None]
if not roots:
    raise RuntimeError(f"No objects found in {in_glb}")

scene.frame_start = 1
scene.frame_end = 49
scene.render.fps = 24

def _set_linear(ob, data_path):
    ad = ob.animation_data
    if not ad or not ad.action:
        return
    fcurves = getattr(ad.action, "fcurves", None)
    if fcurves is None and hasattr(ad.action, "layers"):
        fcurves = [fc for layer in ad.action.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]
    for fc in fcurves or ():
        if fc.data_path == data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

def _apply_preset(target_ob, preset, base_loc, base_scale, action_name):
    bx, by, bz = base_loc
    sx, sy, sz = base_scale
    if preset == "spin":
        for frame, ang in ((1, 0.0), (49, math.tau)):
            target_ob.rotation_euler = (0.0, 0.0, ang)
            target_ob.keyframe_insert(data_path="rotation_euler", frame=frame)
        _set_linear(target_ob, "rotation_euler")
    elif preset == "hover":
        for frame, zoff, ang in (
            (1, 0.0, 0.0),
            (13, 0.18, math.tau * 0.25),
            (25, 0.0, math.tau * 0.5),
            (37, -0.14, math.tau * 0.75),
            (49, 0.0, math.tau),
        ):
            target_ob.location = (bx, by, bz + zoff)
            target_ob.rotation_euler = (0.04 if frame == 13 else (-0.04 if frame == 37 else 0.0), 0.0, ang)
            target_ob.keyframe_insert(data_path="location", frame=frame)
            target_ob.keyframe_insert(data_path="rotation_euler", frame=frame)
        _set_linear(target_ob, "rotation_euler")
    elif preset == "sway":
        for frame, rx, ry in ((1, 0.0, 0.0), (13, 0.12, 0.04), (25, 0.0, 0.0), (37, -0.12, -0.04), (49, 0.0, 0.0)):
            target_ob.rotation_euler = (rx, ry, 0.0)
            target_ob.keyframe_insert(data_path="rotation_euler", frame=frame)
    elif preset == "recoil":
        for frame, yoff, sc in ((1, 0.0, 1.0), (5, -0.25, 1.06), (15, 0.06, 0.96), (25, 0.0, 1.0), (49, 0.0, 1.0)):
            target_ob.location = (bx, by + yoff, bz)
            target_ob.scale = (sx * sc, sy * (2.0 - sc), sz * sc)
            target_ob.keyframe_insert(data_path="location", frame=frame)
            target_ob.keyframe_insert(data_path="scale", frame=frame)
    elif preset == "bounce":
        for frame, sc, zoff in ((1, 1.0, 0.0), (13, 1.1, 0.12), (25, 0.96, 0.0), (37, 1.05, 0.04), (49, 1.0, 0.0)):
            target_ob.scale = (sx * sc, sy * sc, sz * (2.0 - sc))
            target_ob.location = (bx, by, bz + zoff)
            target_ob.keyframe_insert(data_path="scale", frame=frame)
            target_ob.keyframe_insert(data_path="location", frame=frame)
    else:
        for frame, zoff, rx, ry in (
            (1, 0.0, 0.0, 0.0),
            (13, 0.16, 0.05, 0.04),
            (25, 0.0, 0.0, 0.0),
            (37, -0.14, -0.05, -0.04),
            (49, 0.0, 0.0, 0.0),
        ):
            target_ob.location = (bx, by, bz + zoff)
            target_ob.rotation_euler = (rx, ry, 0.0)
            target_ob.keyframe_insert(data_path="location", frame=frame)
            target_ob.keyframe_insert(data_path="rotation_euler", frame=frame)
    if target_ob.animation_data and target_ob.animation_data.action:
        target_ob.animation_data.action.name = action_name

items = [s.strip() for s in raw_spec.split(",") if s.strip()] or ["bob"]
targeted_items = [it for it in items if ":" in it]

if not targeted_items:
    preset = items[0]
    anim_root = bpy.data.objects.new("AnimRoot", None)
    col.objects.link(anim_root)
    anim_root.location = (0.0, 0.0, 0.0)
    for ob in roots:
        ob.parent = anim_root
        ob.matrix_parent_inverse = anim_root.matrix_world.inverted()
    _apply_preset(anim_root, preset, Vector((0.0, 0.0, 0.0)), Vector((1.0, 1.0, 1.0)), f"Anim_{preset}")
else:
    all_scene_obs = [ob for ob in scene.objects if not ob.name.startswith("AnimPivot_")]
    for idx, it in enumerate(items):
        if ":" in it:
            pat, p_name = [x.strip().lower() for x in it.split(":", 1)]
            matches = [ob for ob in all_scene_obs if pat and pat in ob.name.lower()]
            for m_i, ob in enumerate(matches):
                pivot = bpy.data.objects.new(f"AnimPivot_{pat}_{m_i}", None)
                col.objects.link(pivot)
                pivot.parent = ob.parent
                pivot.location = ob.location.copy()
                ob.parent = pivot
                ob.location = (0.0, 0.0, 0.0)
                _apply_preset(pivot, p_name or "bob", pivot.location.copy(), Vector((1.0, 1.0, 1.0)), f"Anim_{pat}_{p_name or 'bob'}")
        else:
            anim_root = bpy.data.objects.new(f"AnimRoot_{idx}", None)
            col.objects.link(anim_root)
            for ob in [o for o in scene.objects if o.parent is None and not o.name.startswith("AnimRoot_")]:
                ob.parent = anim_root
                ob.matrix_parent_inverse = anim_root.matrix_world.inverted()
            _apply_preset(anim_root, it, Vector((0.0, 0.0, 0.0)), Vector((1.0, 1.0, 1.0)), f"Anim_{it}")

ext = out_glb.suffix.lower()
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB" if ext != ".gltf" else "GLTF_SEPARATE",
    export_animations=True,
    export_force_sampling=True,
)
"""

_BLENDER_ASSEMBLE_SCRIPT = r"""
import json
import math
import sys
from collections import deque
from pathlib import Path
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
base_glb = Path(argv[0])
out_glb = Path(argv[1])
payload_raw = json.loads(argv[2]) if len(argv) > 2 else []
if isinstance(payload_raw, list):
    parts_cfg = payload_raw
    base_bbox = None
    stitch_mode = False
    target_height = 1.800
else:
    parts_cfg = list(payload_raw.get("parts") or [])
    base_bbox = payload_raw.get("base_bbox")
    stitch_mode = bool(payload_raw.get("stitch", False))
    target_height = float(payload_raw.get("target_height") or 1.800)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(base_glb))

scene = bpy.context.scene
col = scene.collection


def _mesh_bounds(obs):
    meshes = [o for o in obs if o.type == "MESH"]
    if not meshes:
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))
    xs, ys, zs = [], [], []
    for o in meshes:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            xs.append(wc.x)
            ys.append(wc.y)
            zs.append(wc.z)
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _canonical_node_name(sock, existing):
    base_map = {
        "head": "Head",
        "neck": "Head",
        "neck_head": "Head",
        "head_cap": "Head",
        "hair": "Hair",
        "torso": "Torso",
        "arm_l": "Arm_L",
        "arm_r": "Arm_R",
        "limbs": "Limbs",
        "legs": "Legs",
        "helmet": "Helmet",
        "hat": "Hat",
        "crown": "Crown",
        "cape": "Cape",
        "cloak": "Cape",
        "wings": "Wings",
        "backpack": "Backpack",
        "pauldron_l": "Pauldron_L",
        "shoulder_l": "Pauldron_L",
        "pauldron_r": "Pauldron_R",
        "shoulder_r": "Pauldron_R",
        "pauldrons": "Pauldrons",
        "weapon": "Weapon",
        "sword": "Weapon",
        "staff": "Weapon",
        "hand_r": "Weapon",
        "shield": "Shield",
        "hand_l": "Shield",
    }
    stem = base_map.get(sock.lower(), sock.capitalize() or "Part")
    cand = stem
    idx = 2
    while cand in existing:
        cand = f"{stem}_{idx}"
        idx += 1
    return cand


bpy.context.view_layer.update()
base_obs = list(scene.objects)
bmin, bmax = _mesh_bounds(base_obs)
bcenter = (bmin + bmax) * 0.5
bdims = Vector((max(0.05, bmax.x - bmin.x), max(0.05, bmax.y - bmin.y), max(0.05, bmax.z - bmin.z)))
bw, bd, bh = bdims.x, bdims.y, bdims.z

# Center base horizontally at origin with feet on Z=0 so socket anchors stay predictable.
base_shift = Vector((-bcenter.x, -bcenter.y, -bmin.z))
for ob in base_obs:
    if ob.parent is None:
        ob.location = ob.location + base_shift

bpy.context.view_layer.update()
bmin, bmax = _mesh_bounds(base_obs)
bcenter = (bmin + bmax) * 0.5

# (target_axis_dim, ratio_of_base, anchor_xyz, align_mode)
# align_mode: "bottom" = part pmin.z at anchor.z; "top" = part pmax.z at anchor.z; "center" = part center at anchor
SOCKET_RULES = {
    "head": ("z", 0.22 * bh, Vector((0.0, -0.01 * bd, bmin.z + 0.84 * bh)), "bottom"),
    "neck": ("z", 0.25 * bh, Vector((0.0, -0.01 * bd, bmax.z + 0.21 * bh)), "top"),
    "neck_head": ("z", 0.25 * bh, Vector((0.0, -0.01 * bd, bmax.z + 0.21 * bh)), "top"),
    "head_cap": ("z", 0.25 * bh, Vector((0.0, -0.01 * bd, bmax.z + 0.21 * bh)), "top"),
    "torso": ("z", 0.42 * bh, Vector((0.0, 0.0, bmin.z + 0.48 * bh)), "bottom"),
    "arm_l": ("x", 0.55 * bw, Vector((bmax.x - 0.06 * bw, 0.0, bmin.z + 0.72 * bh)), "center"),
    "arm_r": ("x", 0.55 * bw, Vector((bmin.x + 0.06 * bw, 0.0, bmin.z + 0.72 * bh)), "center"),
    "legs": ("z", 0.52 * bh, Vector((0.0, 0.0, bmin.z)), "bottom"),
    "limbs": ("z", 0.55 * bh, Vector((0.0, 0.0, bmin.z)), "bottom"),
    "helmet": ("x", 0.24 * bh, Vector((0.0, 0.0, bmax.z - 0.14 * bh)), "bottom"),
    "hat": ("x", 0.26 * bh, Vector((0.0, 0.0, bmax.z - 0.08 * bh)), "bottom"),
    "hair": ("z", 0.25 * bh, Vector((0.0, 0.02 * bd, bmax.z - 0.18 * bh)), "bottom"),
    "crown": ("x", 0.18 * bh, Vector((0.0, 0.0, bmax.z - 0.03 * bh)), "bottom"),
    "cape": ("z", 0.62 * bh, Vector((0.0, bmax.y - 0.04 * bd, bmin.z + 0.79 * bh)), "top"),
    "cloak": ("z", 0.65 * bh, Vector((0.0, bmax.y - 0.04 * bd, bmin.z + 0.80 * bh)), "top"),
    "wings": ("z", 0.45 * bh, Vector((0.0, bmax.y + 0.02 * bd, bmin.z + 0.68 * bh)), "center"),
    "backpack": ("z", 0.36 * bh, Vector((0.0, bmax.y + 0.02 * bd, bmin.z + 0.64 * bh)), "center"),
    "pauldron_l": ("x", 0.20 * bw, Vector((bmax.x - 0.08 * bw, 0.0, bmin.z + 0.76 * bh)), "center"),
    "shoulder_l": ("x", 0.20 * bw, Vector((bmax.x - 0.08 * bw, 0.0, bmin.z + 0.76 * bh)), "center"),
    "pauldron_r": ("x", 0.20 * bw, Vector((bmin.x + 0.08 * bw, 0.0, bmin.z + 0.76 * bh)), "center"),
    "shoulder_r": ("x", 0.20 * bw, Vector((bmin.x + 0.08 * bw, 0.0, bmin.z + 0.76 * bh)), "center"),
    "pauldrons": ("x", 0.78 * bw, Vector((0.0, 0.0, bmin.z + 0.77 * bh)), "center"),
    "weapon": ("z", 0.56 * bh, Vector((bmin.x - 0.03 * bw, -0.08 * bd, bmin.z + 0.48 * bh)), "center"),
    "sword": ("z", 0.56 * bh, Vector((bmin.x - 0.03 * bw, -0.08 * bd, bmin.z + 0.48 * bh)), "center"),
    "staff": ("z", 0.85 * bh, Vector((bmin.x - 0.05 * bw, -0.06 * bd, bmin.z + 0.50 * bh)), "center"),
    "hand_r": ("z", 0.45 * bh, Vector((bmin.x - 0.03 * bw, -0.08 * bd, bmin.z + 0.48 * bh)), "center"),
    "shield": ("z", 0.38 * bh, Vector((bmax.x + 0.04 * bw, -0.08 * bd, bmin.z + 0.52 * bh)), "center"),
    "hand_l": ("z", 0.38 * bh, Vector((bmax.x + 0.04 * bw, -0.08 * bd, bmin.z + 0.52 * bh)), "center"),
    # F5 (3D_PLAN 2026-12-29): eye sockets - head-local, small scale. Supplying one
    # eye auto-mirrors to the other; explicit eye_l/eye_r tokens always win.
    "eye_l": ("x", 0.035 * bh, Vector((bcenter.x - 0.035 * bw, -0.045 * bd, bmax.z - 0.055 * bh)), "center"),
    "eye_r": ("x", 0.035 * bh, Vector((bcenter.x + 0.035 * bw, -0.045 * bd, bmax.z - 0.055 * bh)), "center"),
}

_MIRRORED_SOCKET_PAIRS = {
    "eye_l": "eye_r",
    "eye_r": "eye_l",
}

has_base_bbox = (
    isinstance(base_bbox, (list, tuple))
    and len(base_bbox) == 5
    and float(base_bbox[4]) > 0.05
    and float(base_bbox[3]) > 0.05
)
if has_base_bbox:
    full_H = bh / max(0.08, float(base_bbox[2]) - float(base_bbox[1]))
    full_W = bw / max(0.08, float(base_bbox[3]))
    z_floor = bmin.z - float(base_bbox[1]) * full_H
    full_cx = bcenter.x - (float(base_bbox[0]) - 0.5) * full_W
else:
    full_H = bh
    full_W = bw
    z_floor = bmin.z
    full_cx = bcenter.x

_neck_bridge_specs = []
_head_mesh_names = set()


def _base_neck_stats(obs):
    pts = [o.matrix_world @ v.co for o in obs if o.type == "MESH" for v in o.data.vertices]
    if len(pts) < 24:
        return None
    top_band = [p for p in pts if p.z >= bmax.z - 0.025 * bh]
    if len(top_band) < 6:
        top_band = [p for p in pts if p.z >= bmax.z - 0.05 * bh]
    if len(top_band) < 4:
        return None
    xs = sorted(p.x for p in top_band)
    ys = sorted(p.y for p in top_band)
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    y_front = ys[max(0, int(0.03 * len(ys)))]
    rx = 0.5 * (xs[-1] - xs[0])
    ry = 0.5 * (ys[-1] - ys[0])
    r = max(0.02 * bh, min(0.11 * bh, 0.5 * (rx + ry)))
    return Vector((cx, cy, bmax.z)), y_front, r


def _align_head_to_neck(new_obs, target_pos, ref_pt, eff_scale):
    info = _base_neck_stats(base_obs)
    if info is None:
        return target_pos, None
    b_neck_c, b_y_front, b_neck_r = info
    h_pts = [o.matrix_world @ v.co for o in new_obs if o.type == "MESH" for v in o.data.vertices]
    if len(h_pts) < 24:
        return target_pos, (b_neck_c, b_y_front, b_neck_r)
    # Distinguish bare head (neck sits near bottom) from long-hair head (neck sits in 36%..54% throat band above hair tail).
    has_long_hair = (pdims.z * eff_scale) > (0.28 * full_H)
    z_lo = pmin.z + (0.36 * pdims.z if has_long_hair else 0.0)
    z_hi = pmin.z + (0.54 * pdims.z if has_long_hair else 0.25 * pdims.z)
    band = [p for p in h_pts if z_lo <= p.z <= z_hi]
    if len(band) < 12:
        return target_pos, (b_neck_c, b_y_front, b_neck_r)
    ys = sorted(p.y for p in band)
    hy_front = ys[max(0, int(0.03 * len(ys)))]
    neck_r_local = b_neck_r / max(1e-4, eff_scale)
    front_band = [p for p in band if p.y <= hy_front + 2.2 * neck_r_local] or band
    hx_neck = sum(p.x for p in front_band) / len(front_band)
    # In head+hair meshes, the throat cylinder sits ~1.8*neck_r behind the forward chin/curl tip.
    hy_neck = hy_front + (1.85 if has_long_hair else 1.05) * neck_r_local
    adj_x = b_neck_c.x - (hx_neck - ref_pt.x) * eff_scale
    adj_y = b_neck_c.y - (hy_neck - ref_pt.y) * eff_scale
    max_y_shift = max(0.02, 0.70 * b_neck_r)
    adj_y = max(b_neck_c.y - max_y_shift, min(b_neck_c.y + max_y_shift, adj_y))
    # Ensure bottom of front neck overlaps cleanly down into base neck stump rather than hovering above it.
    hz_bot = sorted(p.z for p in front_band)[max(0, int(0.05 * len(front_band)))]
    world_z_bot = target_pos.z + (hz_bot - ref_pt.z) * eff_scale
    adj_z = target_pos.z
    want_top_overlap = b_neck_c.z - 0.045 * full_H
    if world_z_bot > want_top_overlap:
        adj_z -= (world_z_bot - want_top_overlap)
    return Vector((adj_x, adj_y, adj_z)) + off, (b_neck_c, b_y_front, b_neck_r)


# F5 (3D_PLAN 2026-12-29): mirrored-pair auto-expansion. Supplying one eye (or
# any socket in _MIRRORED_SOCKET_PAIRS) without its twin auto-clones the part to
# the opposite socket with an X-mirrored rotation. Explicit opposite tokens win.
_spec_socks = {str(s.get("socket") or "").lower().strip() for s in parts_cfg}
for _s in list(parts_cfg):
    _sk = str(_s.get("socket") or "").lower().strip()
    _twin = _MIRRORED_SOCKET_PAIRS.get(_sk)
    if _twin and _twin not in _spec_socks:
        _mirror = dict(_s)
        _mirror["socket"] = _twin
        _mirror["mirror_x"] = True
        parts_cfg.append(_mirror)
        _spec_socks.add(_twin)

for spec in parts_cfg:
    sock = str(spec.get("socket") or "part").lower().strip()
    part_path = Path(spec["path"])
    before_names = {o.name for o in scene.objects}
    bpy.ops.import_scene.gltf(filepath=str(part_path))
    bpy.context.view_layer.update()
    new_obs = [o for o in scene.objects if o.name not in before_names]
    if not new_obs:
        continue
    pmin, pmax = _mesh_bounds(new_obs)
    pcenter = (pmin + pmax) * 0.5
    pdims = Vector((max(1e-4, pmax.x - pmin.x), max(1e-4, pmax.y - pmin.y), max(1e-4, pmax.z - pmin.z)))

    scale_override = spec.get("scale")
    pbox = spec.get("bbox")
    off = Vector(tuple(float(v) for v in (spec.get("offset") or [0.0, 0.0, 0.0])))

    if has_base_bbox and isinstance(pbox, (list, tuple)) and len(pbox) == 5 and float(pbox[4]) > 0.02:
        tw = max(0.02, float(pbox[3]) * full_W) * 1.035
        th = max(0.02, (float(pbox[2]) - float(pbox[1])) * full_H) * 1.035
        if sock in ("arm_l", "arm_r") or tw > th * 1.15:
            auto_scale = max(tw, th) / max(1e-4, max(pdims.x, pdims.z))
        else:
            auto_scale = th / max(1e-4, pdims.z)
        eff_scale = auto_scale * float(scale_override) if scale_override is not None else auto_scale
        tx = full_cx + (float(pbox[0]) - 0.5) * full_W
        tz = z_floor + 0.5 * (float(pbox[1]) + float(pbox[2])) * full_H
        scaled_w = pdims.x * eff_scale
        scaled_h = pdims.z * eff_scale
        # Guarantee slight seam overlap with base geometry so Boolean UNION stays connected.
        if sock == "arm_l" and (tx - 0.5 * scaled_w) > (bmax.x - 0.015 * full_H):
            tx = (bmax.x - 0.015 * full_H) + 0.5 * scaled_w
        elif sock == "arm_r" and (tx + 0.5 * scaled_w) < (bmin.x + 0.015 * full_H):
            tx = (bmin.x + 0.015 * full_H) - 0.5 * scaled_w
        elif sock in ("head", "neck", "neck_head", "head_cap") and (tz - 0.5 * scaled_h) > (bmax.z - 0.015 * full_H):
            tz = (bmax.z - 0.015 * full_H) + 0.5 * scaled_h
        elif sock == "legs" and (tz + 0.5 * scaled_h) < (bmin.z + 0.015 * full_H):
            tz = (bmin.z + 0.015 * full_H) - 0.5 * scaled_h
        target_pos = Vector((tx, bcenter.y, tz)) + off
        ref_pt = pcenter
        if sock in ("head", "neck", "neck_head", "head_cap"):
            target_pos, neck_meta = _align_head_to_neck(new_obs, target_pos, ref_pt, eff_scale)
            if neck_meta is not None:
                _neck_bridge_specs.append(neck_meta)
    else:
        rule = SOCKET_RULES.get(sock)
        if rule is not None:
            axis, target_len, anchor, align_mode = rule
            if sock in ("neck", "neck_head", "head_cap") and pdims.z > pdims.x * 1.15:
                target_len = max(target_len, min(0.55 * bh, 0.30 * bh * (pdims.z / max(1e-4, pdims.x))))
            cur_len = pdims.x if axis == "x" else (pdims.y if axis == "y" else pdims.z)
            auto_scale = target_len / max(1e-4, cur_len)
            eff_scale = auto_scale * float(scale_override) if scale_override is not None else auto_scale
        else:
            anchor = Vector((0.0, 0.0, bmin.z))
            align_mode = "bottom"
            eff_scale = float(scale_override) if scale_override is not None else 1.0

        target_pos = anchor + off
        if align_mode == "bottom":
            ref_pt = Vector((pcenter.x, pcenter.y, pmin.z))
        elif align_mode == "top":
            ref_pt = Vector((pcenter.x, pcenter.y, pmax.z))
        else:
            ref_pt = pcenter
        if sock in ("head", "neck", "neck_head", "head_cap"):
            target_pos, neck_meta = _align_head_to_neck(new_obs, target_pos, ref_pt, eff_scale)
            if neck_meta is not None:
                _neck_bridge_specs.append(neck_meta)

    node_name = _canonical_node_name(sock, {o.name for o in scene.objects})
    pivot = bpy.data.objects.new(node_name, None)
    col.objects.link(pivot)
    pivot.location = target_pos
    pivot.scale = (eff_scale, eff_scale, eff_scale)

    # F5 (2026-12-29): consume mirror_x flag for auto-mirrored parts. Rotating the
    # pivot 180° around Z flips the part to the opposite side (e.g. right eye → left eye).
    if spec.get("mirror_x", False):
        pivot.rotation_euler = (0.0, 0.0, math.pi)  # 180° around Z-axis

    for ob in new_obs:
        if sock in ("head", "neck", "neck_head", "head_cap") and ob.type == "MESH":
            _head_mesh_names.add(ob.name)
        if ob.parent is None:
            ob.location = ob.location - ref_pt
            ob.parent = pivot

# Final floor ground pass so feet/cape never dip below Z=0 after assembly.
bpy.context.view_layer.update()
all_obs = list(scene.objects)
fmin, fmax = _mesh_bounds(all_obs)
fcenter = (fmin + fmax) * 0.5
final_shift = Vector((-fcenter.x, -fcenter.y, -fmin.z))
for ob in all_obs:
    if ob.parent is None:
        ob.location = ob.location + final_shift


def _weld_mesh(obj, dist=1e-5):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=dist)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _mesh_stats(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bd = sum(1 for e in bm.edges if e.is_boundary)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    bm.free()
    return bd, nm, tris


if stitch_mode:
    bpy.context.view_layer.update()
    meshes = [o for o in list(scene.objects) if o.type == "MESH"]
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in [o for o in list(scene.objects) if o.type == "EMPTY"]:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()

    for o in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        _weld_mesh(o, dist=1e-5)

    # Keep separate high-res painted copies of base vs attached parts so seam smoothing and per-part cross-fade baking
    # never bleed dark interior undersides or occlusion creases across the seam.
    def _dup_mesh(src_o, name):
        dup = src_o.copy()
        dup.data = src_o.data.copy()
        dup.name = name
        col.objects.link(dup)
        return dup

    hi_base = _dup_mesh(meshes[0], "__Hi_Base")
    hi_part_obs = [_dup_mesh(src_o, f"__Hi_Part_{i}") for i, src_o in enumerate(meshes[1:])]
    hi_parts = None
    if hi_part_obs:
        bpy.ops.object.select_all(action="DESELECT")
        for ho in hi_part_obs:
            ho.select_set(True)
        bpy.context.view_layer.objects.active = hi_part_obs[0]
        if len(hi_part_obs) > 1:
            bpy.ops.object.join()
        hi_parts = bpy.context.view_layer.objects.active
        hi_parts.name = "__Hi_Parts"

    hi_all_obs = [_dup_mesh(hi_base, "__HiAll_Base")]
    if hi_parts is not None:
        hi_all_obs.append(_dup_mesh(hi_parts, "__HiAll_Parts"))
    bpy.ops.object.select_all(action="DESELECT")
    for ho in hi_all_obs:
        ho.select_set(True)
    bpy.context.view_layer.objects.active = hi_all_obs[0]
    if len(hi_all_obs) > 1:
        bpy.ops.object.join()
    hi_src = bpy.context.view_layer.objects.active
    hi_src.name = "HighSource"

    target = meshes[0]
    bridge_obs = []
    for b_idx, (b_neck_c, _b_y_front, b_neck_r) in enumerate(_neck_bridge_specs):
        # Solid internal neck-core bridge kept as a clean closed object (never injected into HighSource).
        bridge_c = Vector((
            b_neck_c.x + final_shift.x,
            b_neck_c.y + final_shift.y,
            b_neck_c.z + final_shift.z + 0.006 * full_H,
        ))
        bm_br = bmesh.new()
        bmesh.ops.create_cone(
            bm_br,
            cap_ends=True,
            cap_tris=True,
            segments=24,
            radius1=max(0.012, b_neck_r * 0.56),
            radius2=max(0.012, b_neck_r * 0.52),
            depth=max(0.04, 0.08 * full_H),
            matrix=Matrix.Translation(bridge_c),
        )
        me_br = bpy.data.meshes.new(f"__NeckBridge_{b_idx}")
        bm_br.to_mesh(me_br)
        bm_br.free()
        ob_br = bpy.data.objects.new(f"__NeckBridge_{b_idx}", me_br)
        col.objects.link(ob_br)
        bridge_obs.append(ob_br)

    # EXACT Boolean UNION can erase open/non-manifold AI-generated shells; only run Boolean when all meshes are closed manifold.
    all_closed_manifold = all(_mesh_stats(m)[0] == 0 and _mesh_stats(m)[1] == 0 for m in meshes)
    force_voxel = not all_closed_manifold
    parts_to_merge = list(meshes[1:]) + bridge_obs
    if all_closed_manifold:
        for part_ob in parts_to_merge:
            bpy.ops.object.select_all(action="DESELECT")
            target.select_set(True)
            bpy.context.view_layer.objects.active = target
            mod = target.modifiers.new("UnionPart", "BOOLEAN")
            mod.operation = "UNION"
            mod.object = part_ob
            try:
                mod.solver = "EXACT"
            except Exception:
                pass
            applied_ok = False
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
                applied_ok = True
            except Exception:
                target.modifiers.remove(mod)
            if applied_ok:
                bpy.data.objects.remove(part_ob, do_unlink=True)
            else:
                part_ob.select_set(True)
                bpy.context.view_layer.objects.active = target
                bpy.ops.object.join()
                force_voxel = True
            _weld_mesh(target, dist=1e-5)
    elif parts_to_merge:
        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        for part_ob in parts_to_merge:
            part_ob.select_set(True)
        bpy.context.view_layer.objects.active = target
        bpy.ops.object.join()
        _weld_mesh(target, dist=1e-5)

    bd, nm, tris = _mesh_stats(target)
    if force_voxel or bd > 0 or nm > 0:
        tmin, tmax = _mesh_bounds([target])
        cur_h = max(0.05, tmax.z - tmin.z)
        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        bpy.context.view_layer.objects.active = target
        rm = target.modifiers.new("WatertightRemesh", "REMESH")
        rm.mode = "VOXEL"
        rm.voxel_size = max(0.003, min(0.012, cur_h * 0.0032))
        rm.use_smooth_shade = True
        bpy.ops.object.modifier_apply(modifier=rm.name)
        _weld_mesh(target, dist=1e-5)

    # Normalize stitched mesh and high-res sources together to target_height and ground at Z=0.
    bpy.context.view_layer.update()
    tmin, tmax = _mesh_bounds([target])
    cur_h = max(0.05, tmax.z - tmin.z)
    norm_scale = target_height / cur_h
    norm_objs = [target, hi_src, hi_base] + ([hi_parts] if hi_parts is not None else [])
    for obj_n in norm_objs:
        obj_n.scale = (norm_scale, norm_scale, norm_scale)
    bpy.ops.object.select_all(action="DESELECT")
    for obj_n in norm_objs:
        obj_n.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    tmin, tmax = _mesh_bounds([target])
    tcenter = (tmin + tmax) * 0.5
    norm_shift = Vector((-tcenter.x, -tcenter.y, -tmin.z))
    for obj_n in norm_objs:
        obj_n.location = obj_n.location + norm_shift
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Build BVH trees of base vs attached parts in normalized world space to smooth ONLY the 3D seam band
    # (melts flared collar/neck steps into the chest while keeping face, eyes, hair, and hands crisp).
    bvh_base = None
    bvh_parts = None
    if hi_parts is not None:
        bm_b = bmesh.new()
        bm_b.from_mesh(hi_base.data)
        bmesh.ops.triangulate(bm_b, faces=bm_b.faces[:])
        bvh_base = BVHTree.FromBMesh(bm_b)
        bm_b.free()

        bm_p = bmesh.new()
        bm_p.from_mesh(hi_parts.data)
        bmesh.ops.triangulate(bm_p, faces=bm_p.faces[:])
        bvh_parts = BVHTree.FromBMesh(bm_p)
        bm_p.free()

        if len(target.data.vertices) >= 3000:
            seam_r = max(0.025, 0.032 * target_height)
            vg = target.vertex_groups.new(name="SeamBand")
            for v in target.data.vertices:
                hb = bvh_base.find_nearest(v.co)
                hp = bvh_parts.find_nearest(v.co)
                if hb[3] is None or hp[3] is None:
                    continue
                d_max = max(float(hb[3]), float(hp[3]))
                if d_max < seam_r:
                    w = (1.0 - d_max / seam_r) ** 1.35
                    if w > 0.01:
                        vg.add([v.index], float(w), "REPLACE")
            if len(target.vertex_groups):
                bpy.ops.object.select_all(action="DESELECT")
                target.select_set(True)
                bpy.context.view_layer.objects.active = target
                sm = target.modifiers.new("SeamSmooth", "SMOOTH")
                sm.factor = 0.5
                sm.iterations = 32
                sm.vertex_group = "SeamBand"
                bpy.ops.object.modifier_apply(modifier=sm.name)
                _weld_mesh(target, dist=1e-5)

    _bd2, _nm2, tris = _mesh_stats(target)
    if tris > 75000:
        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        bpy.context.view_layer.objects.active = target
        dec = target.modifiers.new("DecimateCap", "DECIMATE")
        dec.ratio = max(0.05, min(1.0, 70000.0 / float(tris)))
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)

    bm = bmesh.new()
    bm.from_mesh(target.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(target.data)
    bm.free()
    for poly in target.data.polygons:
        poly.use_smooth = True
    target.data.update()
    target.name = "Character"

    # Store smooth base->part blend weight (R) and seam-band proximity mask (G) per vertex.
    if bvh_base is not None and bvh_parts is not None:
        blend_r = max(0.024, 0.030 * target_height)
        seam_mask_r = max(0.025, 0.034 * target_height)
        ca = target.data.color_attributes.new(name="PartWeight", type="FLOAT_COLOR", domain="POINT")
        w_vals = []
        for v in target.data.vertices:
            hb = bvh_base.find_nearest(v.co)
            hp = bvh_parts.find_nearest(v.co)
            db = float(hb[3]) if hb[3] is not None else 1.0
            dp = float(hp[3]) if hp[3] is not None else 1.0
            t = max(0.0, min(1.0, 0.5 + (db - dp) / (2.0 * blend_r)))
            t = t * t * (3.0 - 2.0 * t)
            d_max = max(db, dp)
            sw = max(0.0, min(1.0, 1.0 - d_max / seam_mask_r))
            sw = sw * sw * (3.0 - 2.0 * sw)
            w_vals.extend((t, sw, 0.0, 1.0))
        ca.data.foreach_set("color", w_vals)

    # Strip source materials/UVs on target and bake unified atlas from HighSource.
    target.data.materials.clear()
    while target.data.uv_layers:
        target.data.uv_layers.remove(target.data.uv_layers[0])
    target.data.uv_layers.new(name="UVMap")

    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    mat = bpy.data.materials.new("Character_Mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out_node = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    ATLAS_SZ = 2048
    albedo_img = bpy.data.images.new("Character_Albedo", width=ATLAS_SZ, height=ATLAS_SZ, alpha=True)
    normal_img = bpy.data.images.new("Character_Normal", width=ATLAS_SZ, height=ATLAS_SZ, alpha=True)
    normal_img.colorspace_settings.name = "Non-Color"

    alb_tex = nodes.new("ShaderNodeTexImage")
    alb_tex.image = albedo_img
    nrm_tex = nodes.new("ShaderNodeTexImage")
    nrm_tex.image = normal_img
    nrm_map = nodes.new("ShaderNodeNormalMap")
    nrm_map.inputs["Strength"].default_value = 0.60

    links.new(alb_tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(nrm_tex.outputs["Color"], nrm_map.inputs["Color"])
    links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])
    target.data.materials.append(mat)

    def _inpaint_rgba(arr, *, default_rgb=(0.65, 0.55, 0.48), passes=28):
        # Fill missed transparent texels (alpha < 0.5) from valid neighbor pixels to eliminate black crease artifacts.
        rgb = arr[:, :, :3].copy()
        valid = arr[:, :, 3] > 0.5
        if not np.any(valid):
            rgb[:, :, 0] = default_rgb[0]
            rgb[:, :, 1] = default_rgb[1]
            rgb[:, :, 2] = default_rgb[2]
            return np.concatenate([rgb, np.ones((*rgb.shape[:2], 1), dtype=np.float32)], axis=2)
        for _ in range(passes):
            missing = ~valid
            if not np.any(missing):
                break
            acc = np.zeros_like(rgb)
            cnt = np.zeros(valid.shape, dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
                if dy == -1:
                    sv[-1, :] = False
                elif dy == 1:
                    sv[0, :] = False
                if dx == -1:
                    sv[:, -1] = False
                elif dx == 1:
                    sv[:, 0] = False
                sr = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
                acc += sr * sv[:, :, None]
                cnt += sv.astype(np.float32)
            fill = missing & (cnt > 0.5)
            if not np.any(fill):
                break
            rgb[fill] = acc[fill] / cnt[fill, None]
            valid[fill] = True
        if np.any(~valid):
            mean_c = rgb[valid].mean(axis=0)
            rgb[~valid] = mean_c
        return np.concatenate([rgb, np.ones((*rgb.shape[:2], 1), dtype=np.float32)], axis=2)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.bake.use_selected_to_active = True
    # Tight cage extrusion (4mm) prevents ray crossover across cleavage, armpits, and hair-on-shoulder gaps.
    scene.render.bake.cage_extrusion = 0.004
    scene.render.bake.max_ray_distance = 0.032
    scene.render.bake.margin = 4
    scene.render.bake.use_clear = True
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True

    def _bake_diffuse_from(src_obj, img_name):
        img = bpy.data.images.new(img_name, width=ATLAS_SZ, height=ATLAS_SZ, alpha=True)
        img.pixels.foreach_set(np.zeros(ATLAS_SZ * ATLAS_SZ * 4, dtype=np.float32))
        alb_tex.image = img
        bpy.ops.object.select_all(action="DESELECT")
        src_obj.select_set(True)
        target.select_set(True)
        bpy.context.view_layer.objects.active = target
        for nd in nodes:
            nd.select = False
        alb_tex.select = True
        nodes.active = alb_tex
        scene.cycles.samples = 2
        try:
            bpy.ops.object.bake(type="DIFFUSE")
        except Exception:
            pass
        buf = np.empty(ATLAS_SZ * ATLAS_SZ * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape(ATLAS_SZ, ATLAS_SZ, 4)
        bpy.data.images.remove(img)
        return arr

    s_mask = None
    if hi_parts is not None and "PartWeight" in target.data.color_attributes:
        arr_b = _bake_diffuse_from(hi_base, "__AlbBase")
        arr_p = _bake_diffuse_from(hi_parts, "__AlbParts")

        # Bake PartWeight vertex attribute (R=part blend, G=seam proximity) onto 512x512 mask and upsample.
        MASK_SZ = 512
        mask_img = bpy.data.images.new("__SeamMask", width=MASK_SZ, height=MASK_SZ, alpha=False)
        attr_nd = nodes.new("ShaderNodeAttribute")
        attr_nd.attribute_name = "PartWeight"
        emit_nd = nodes.new("ShaderNodeEmission")
        links.new(attr_nd.outputs["Color"], emit_nd.inputs["Color"])
        links.new(emit_nd.outputs["Emission"], out_node.inputs["Surface"])
        alb_tex.image = mask_img
        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        bpy.context.view_layer.objects.active = target
        for nd in nodes:
            nd.select = False
        alb_tex.select = True
        nodes.active = alb_tex
        scene.render.bake.use_selected_to_active = False
        scene.cycles.samples = 1
        try:
            bpy.ops.object.bake(type="EMIT")
        except Exception:
            pass
        mbuf = np.empty(MASK_SZ * MASK_SZ * 4, dtype=np.float32)
        mask_img.pixels.foreach_get(mbuf)
        m_rgba = mbuf.reshape(MASK_SZ, MASK_SZ, 4)
        scale_f = ATLAS_SZ // MASK_SZ
        t_mask = np.repeat(np.repeat(m_rgba[:, :, 0], scale_f, axis=0), scale_f, axis=1)
        s_mask = np.repeat(np.repeat(m_rgba[:, :, 1], scale_f, axis=0), scale_f, axis=1)
        bpy.data.images.remove(mask_img)
        nodes.remove(attr_nd)
        nodes.remove(emit_nd)
        links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        scene.render.bake.use_selected_to_active = True

        vb = arr_b[:, :, 3] > 0.5
        vp = arr_p[:, :, 3] > 0.5
        both = vb & vp
        only_b = vb & (~vp)
        only_p = vp & (~vb)
        comp = np.zeros((ATLAS_SZ, ATLAS_SZ, 4), dtype=np.float32)
        comp[only_b, :3] = arr_b[only_b, :3]
        comp[only_b, 3] = 1.0
        comp[only_p, :3] = arr_p[only_p, :3]
        comp[only_p, 3] = 1.0
        # Inside overlapping seams, suppress dark collar-underside shadows on attached part so base skin wins cleanly.
        tb = t_mask.copy()
        lum_b = 0.299 * arr_b[:, :, 0] + 0.587 * arr_b[:, :, 1] + 0.114 * arr_b[:, :, 2]
        lum_p = 0.299 * arr_p[:, :, 0] + 0.587 * arr_p[:, :, 1] + 0.114 * arr_p[:, :, 2]
        dark_lip = both & (s_mask > 0.20) & (tb < 0.80) & (lum_p < 0.72 * lum_b)
        tb[dark_lip] *= 0.15
        tb_both = tb[both, None]
        comp[both, :3] = (1.0 - tb_both) * arr_b[both, :3] + tb_both * arr_p[both, :3]
        comp[both, 3] = 1.0
        comp = _inpaint_rgba(comp, passes=28)
        # Softly feather albedo ONLY inside the immediate seam band to erase any micro-ridge line.
        seam_px = s_mask > 0.35
        if np.any(seam_px):
            rgb_f = comp[:, :, :3].copy()
            for _ in range(3):
                nb = (
                    rgb_f
                    + np.roll(rgb_f, 1, axis=0)
                    + np.roll(rgb_f, -1, axis=0)
                    + np.roll(rgb_f, 1, axis=1)
                    + np.roll(rgb_f, -1, axis=1)
                ) * 0.2
                w_b = np.clip((s_mask[seam_px] - 0.35) * 1.1, 0.0, 0.65)[:, None]
                rgb_f[seam_px] = (1.0 - w_b) * rgb_f[seam_px] + w_b * nb[seam_px]
            comp[:, :, :3] = rgb_f
    else:
        comp = _inpaint_rgba(_bake_diffuse_from(hi_src, "__AlbAll"), passes=28)

    alb_tex.image = albedo_img
    albedo_img.pixels.foreach_set(comp.ravel())
    albedo_img.pack()

    # Bake normals with transparent miss detection, then flatten normal map across SeamBand so the
    # unsmoothed collar ledge in HighSource never casts a fake shadow crease across the smoothed seam.
    nrm_init = np.zeros((ATLAS_SZ, ATLAS_SZ, 4), dtype=np.float32)
    nrm_init[:, :, 0] = 0.5
    nrm_init[:, :, 1] = 0.5
    nrm_init[:, :, 2] = 1.0
    normal_img.pixels.foreach_set(nrm_init.ravel())
    bpy.ops.object.select_all(action="DESELECT")
    hi_src.select_set(True)
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    for nd in nodes:
        nd.select = False
    nrm_tex.select = True
    nodes.active = nrm_tex
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.004
    scene.render.bake.max_ray_distance = 0.025
    scene.cycles.samples = 4
    try:
        bpy.ops.object.bake(type="NORMAL")
    except Exception:
        pass
    nbuf = np.empty(ATLAS_SZ * ATLAS_SZ * 4, dtype=np.float32)
    normal_img.pixels.foreach_get(nbuf)
    narr = nbuf.reshape(ATLAS_SZ, ATLAS_SZ, 4)
    n_miss = narr[:, :, 3] < 0.5
    narr[n_miss, 0] = 0.5
    narr[n_miss, 1] = 0.5
    narr[n_miss, 2] = 1.0
    if s_mask is not None:
        flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)
        sn = np.clip(s_mask * 1.25, 0.0, 1.0)[:, :, None]
        narr[:, :, :3] = (1.0 - sn) * narr[:, :, :3] + sn * flat_n
    narr[:, :, 3] = 1.0
    normal_img.pixels.foreach_set(narr.ravel())
    normal_img.pack()

    for rm_o in [hi_src, hi_base] + ([hi_parts] if hi_parts is not None else []):
        bpy.data.objects.remove(rm_o, do_unlink=True)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

ext = out_glb.suffix.lower()
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB" if ext != ".gltf" else "GLTF_SEPARATE",
    export_materials="EXPORT",
)
"""

def _parse_assemble_part_token(token: str, *, cwd: str | None) -> tuple[dict[str, Any] | None, str]:
    """Parse `<socket>:<part.glb>[@scale][@dx,dy,dz][@bbox:cx,z0,z1,w,h]` into a structured spec."""
    raw = (token or "").strip()
    if not raw or ":" not in raw:
        return None, f"expected <socket>:<part.glb>, got '{raw}'"
    sock_raw, rest = raw.split(":", 1)
    sock = sock_raw.strip().lower()
    if not sock or not rest.strip():
        return None, f"invalid socket spec '{raw}'"
    segs = [s.strip() for s in rest.split("@") if s.strip()]
    part_path = resolve_cwd_path(segs[0], cwd)
    if not part_path.is_file():
        return None, f"part mesh not found: {part_path}"
    scale_val: float | None = None
    offset_val = [0.0, 0.0, 0.0]
    bbox_val: list[float] | None = None
    for mod in segs[1:]:
        if mod.lower().startswith("bbox:"):
            coords = [c.strip() for c in mod.split(":", 1)[1].split(",")]
            if len(coords) != 5:
                return None, f"invalid @bbox:cx,z0,z1,w,h modifier in '{raw}'"
            try:
                bbox_val = [float(c) for c in coords]
            except ValueError:
                return None, f"non-numeric @bbox modifier in '{raw}'"
        elif "," in mod:
            coords = [c.strip() for c in mod.split(",")]
            if len(coords) != 3:
                return None, f"invalid @x,y,z offset in '{raw}'"
            try:
                offset_val = [float(coords[0]), float(coords[1]), float(coords[2])]
            except ValueError:
                return None, f"non-numeric @x,y,z offset in '{raw}'"
        else:
            try:
                scale_val = max(0.01, min(100.0, float(mod)))
            except ValueError:
                return None, f"invalid @scale modifier '{mod}' in '{raw}'"
    out_spec: dict[str, Any] = {
        "socket": sock,
        "path": str(part_path),
        "scale": scale_val,
        "offset": offset_val,
    }
    if bbox_val is not None:
        out_spec["bbox"] = bbox_val
    return out_spec, ""
