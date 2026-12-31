"""Build textured, rigged & animated CC0 Mesh2Motion creatures -> GLB (`scripts/build_cc0_creatures.py`).

Run headless with:
    blender -b --factory-startup --python scripts/build_cc0_creatures.py

Applies natural multi-tone fur/feather/hide textures to untextured CC0 meshes (`real-wolf`,
`deer`, `horse`, `eagle`), preserves existing artist textures (`fox`, `dragon`), aligns each
mesh to its matching Mesh2Motion CC0 armature (`rig-fox`, `rig-dragon`, `rig-bird`), binds
weights via `ARMATURE_AUTO`, packs real CC0 animation clips (`Idle`, `Walk`, `Run`, `Howl`,
`Fly Flap`, `Roar`, `Flap`, `Glide`), and exports self-contained `.glb` files!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

ROOT = Path("/home/ginarks/.gintools/assets/library/world_packs/mesh2motion")
RIGS = ROOT / "rigs"
OUT = ROOT / "glb"


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _apply_modifiers(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass


def _paint_procedural_fur_material(
    obj: bpy.types.Object,
    name: str,
    *,
    belly_rgb: tuple[float, float, float],
    body_rgb: tuple[float, float, float],
    back_rgb: tuple[float, float, float],
    roughness: float = 0.78,
    head_white: bool = False,
    beak_rgb: tuple[float, float, float] | None = None,
    tail_white: bool = False,
) -> None:
    """Create a rich, baked 512x512 multi-tone PBR fur/feather texture directly from object bounds!"""
    # Ensure UV layer exists
    mesh = obj.data
    if not mesh.uv_layers:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")

    # Compute object-space bounding box
    pts = [v.co for v in mesh.vertices]
    if not pts:
        return
    zmin, zmax = min(p.z for p in pts), max(p.z for p in pts)
    ymin, ymax = min(p.y for p in pts), max(p.y for p in pts)
    zspan = max(1e-4, zmax - zmin)
    yspan = max(1e-4, ymax - ymin)

    # Create or replace vertex color attribute 'Col' so even fast GLB loaders show lush coats!
    if "CoatColor" not in mesh.color_attributes:
        mesh.color_attributes.new(name="CoatColor", type="BYTE_COLOR", domain="CORNER")
    col_attr = mesh.color_attributes["CoatColor"]
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            co = mesh.vertices[vi].co
            uz = (co.z - zmin) / zspan          # 0=paws/belly, 1=back/ears
            uy = (co.y - ymin) / yspan          # 0=front/head or tail depending on facing
            # Smooth dorsal-to-ventral coat gradient + subtle organic variation
            noise = 0.045 * math.sin(co.x * 9.0 + co.y * 5.0) * math.cos(co.z * 7.0)
            t = max(0.0, min(1.0, uz + noise))
            if t < 0.42:
                k = t / 0.42
                r = belly_rgb[0] * (1 - k) + body_rgb[0] * k
                g = belly_rgb[1] * (1 - k) + body_rgb[1] * k
                b = belly_rgb[2] * (1 - k) + body_rgb[2] * k
            else:
                k = (t - 0.42) / 0.58
                r = body_rgb[0] * (1 - k) + back_rgb[0] * k
                g = body_rgb[1] * (1 - k) + back_rgb[1] * k
                b = body_rgb[2] * (1 - k) + back_rgb[2] * k
            # Optional bald-eagle white head & tail fan + amber beak!
            if head_white and uy < 0.28 and uz > 0.42:
                r, g, b = 0.94, 0.93, 0.90
                if beak_rgb is not None and uy < 0.14 and uz < 0.62:
                    r, g, b = beak_rgb
            if tail_white and uy > 0.78:
                r, g, b = 0.92, 0.91, 0.88
            col_attr.data[li].color = (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)), 1.0)

    # Also bake into a crisp 512x512 UV image texture so EVERY renderer (incl. `gpu_renderer.py`) shows it!
    mat = bpy.data.materials.new(name=f"Mat_{name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    vcol_n = nt.nodes.new("ShaderNodeVertexColor")
    vcol_n.layer_name = "CoatColor"
    nt.links.new(vcol_n.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    # Bake vertex color directly into a packed PNG texture for universal glTF 2.0 compatibility!
    img = bpy.data.images.new(f"{name}_coat", width=512, height=512)
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = img
    nt.nodes.active = tex_n
    mesh.materials.clear()
    mesh.materials.append(mat)

    # Use EMIT bake of CoatColor so lighting never darkens the albedo map!
    emit_n = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(vcol_n.outputs["Color"], emit_n.inputs["Color"])
    nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.device = "CPU"
    bpy.context.scene.cycles.samples = 1
    try:
        bpy.ops.object.bake(type="EMIT", margin=8, use_clear=True)
        img.pack()
        nt.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        nt.nodes.remove(emit_n)
        nt.nodes.remove(vcol_n)
    except Exception as exc:
        print(f"[bake] fallback vertex-color for {name}: {exc}")
        nt.links.new(vcol_n.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])


def _get_world_bbox(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
    return mn, mx


def _append_actions(arm_obj: bpy.types.Object, anim_files: list[tuple[str, str]]) -> list[str]:
    """Append real CC0 Mesh2Motion actions onto NLA tracks on `arm_obj`."""
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    loaded: list[str] = []
    for fname, clip_name in anim_files:
        fp = RIGS / fname
        if not fp.is_file():
            continue
        with bpy.data.libraries.load(str(fp), link=False) as (data_from, data_to):
            want = [a for a in data_from.actions if not a.startswith("RIG_")]
            if want:
                data_to.actions = [want[0]]
        if not data_to.actions:
            continue
        act = data_to.actions[0]
        if act is None:
            continue
        act.name = clip_name
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = clip_name
        start_f = int(act.frame_range[0])
        track.strips.new(clip_name, start_f, act)
        loaded.append(clip_name)
    return loaded


def _build_creature(
    blend_name: str,
    out_name: str,
    *,
    rig_blend: str | None = None,
    anim_files: list[tuple[str, str]] | None = None,
    coat: dict[str, Any] | None = None,
    keep_textures: bool = False,
) -> None:
    _clear_scene()
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / blend_name))
    meshes = [o for o in list(bpy.data.objects) if o.type == "MESH"]
    for m in meshes:
        _apply_modifiers(m)

    # Remove non-mesh helper cameras/lights/existing empties
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    # Paint crisp multi-tone PBR fur/feather coat onto untextured creatures (skip if artist-textured!)
    if coat is not None and not keep_textures:
        # Join multi-part meshes only for the main body if desired — paint every mesh > 40 verts
        body_meshes = [m for m in meshes if len(m.data.vertices) >= 40]
        if body_meshes:
            bpy.ops.object.select_all(action="DESELECT")
            main_m = max(body_meshes, key=lambda o: len(o.data.vertices))
            _paint_procedural_fur_material(main_m, out_name, **coat)

    # Optionally bind to real CC0 Mesh2Motion Armature & attach real CC0 animations!
    clips_loaded: list[str] = []
    if rig_blend and (RIGS / rig_blend).is_file():
        with bpy.data.libraries.load(str(RIGS / rig_blend), link=False) as (df, dt):
            dt.objects = [o for o in df.objects if "Armature" in o]
        arm_objs = [o for o in dt.objects if o is not None and o.type == "ARMATURE"]
        if arm_objs:
            arm = arm_objs[0]
            bpy.context.collection.objects.link(arm)
            bpy.context.view_layer.update()
            # Align mesh bounding box center & ground onto the armature bounds
            m_min, m_max = _get_world_bbox(meshes)
            a_min, a_max = _get_world_bbox([arm])
            m_h = max(0.1, m_max.z - m_min.z)
            a_h = max(0.1, a_max.z - a_min.z)
            m_len = max(0.1, m_max.y - m_min.y)
            a_len = max(0.1, a_max.y - a_min.y)
            sc = (a_h / m_h + a_len / m_len) * 0.5
            # Uniformly fit mesh onto rig
            for m in meshes:
                m.scale = m.scale * sc
            bpy.context.view_layer.update()
            m_min, m_max = _get_world_bbox(meshes)
            m_ctr = (m_min + m_max) * 0.5
            a_ctr = (a_min + a_max) * 0.5
            shift = Vector((a_ctr.x - m_ctr.x, a_ctr.y - m_ctr.y, a_min.z - m_min.z))
            for m in meshes:
                m.location = m.location + shift
            bpy.context.view_layer.update()

            # Automatic bone weights (fallback cleanly if mesh topology is sparse)
            bpy.ops.object.select_all(action="DESELECT")
            for m in meshes:
                m.select_set(True)
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            try:
                bpy.ops.object.parent_set(type="ARMATURE_AUTO")
            except Exception as exc:
                print(f"[rig] auto-weight fallback for {out_name}: {exc}")
                bpy.ops.object.parent_set(type="OBJECT", keep_transform=True)
            if anim_files:
                clips_loaded = _append_actions(arm, anim_files)

    OUT.mkdir(parents=True, exist_ok=True)
    out_glb = OUT / f"{out_name}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_apply=False,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_def_bones=True,
        export_animations=True,
        export_nla_strips=True,
    )
    print(f"[cc0_build] {out_glb.name}: {out_glb.stat().st_size:,}B  clips={clips_loaded}")


def main() -> None:
    _build_creature(
        "model-real-wolf.blend", "real-wolf",
        rig_blend="rig-fox.blend",
        anim_files=[
            ("animation-fox-idle.blend", "Idle_Loop"),
            ("animation-fox-walk.blend", "Walk_Loop"),
            ("animation-fox-run.blend", "Run_Loop"),
            ("animation-fox-howl.blend", "Howl"),
        ],
        coat={"belly_rgb": (0.76, 0.72, 0.66), "body_rgb": (0.44, 0.43, 0.41), "back_rgb": (0.18, 0.17, 0.16), "roughness": 0.86},
    )
    _build_creature(
        "model-fox.blend", "fox",
        rig_blend="rig-fox.blend",
        anim_files=[
            ("animation-fox-idle.blend", "Idle_Loop"),
            ("animation-fox-walk.blend", "Walk_Loop"),
            ("animation-fox-run.blend", "Run_Loop"),
            ("animation-fox-howl.blend", "Howl"),
        ],
        keep_textures=True,
    )
    _build_creature(
        "model-dragon.blend", "dragon",
        rig_blend="rig-dragon.blend",
        anim_files=[
            ("animation-dragon-idle.blend", "Idle_Loop"),
            ("animation-dragon-walk.blend", "Walk_Loop"),
            ("animation-dragon-fly-flap.blend", "Fly_Flap"),
            ("animation-dragon-roar.blend", "Roar"),
        ],
        keep_textures=True,
    )
    _build_creature(
        "model-eagle.blend", "eagle",
        rig_blend="rig-bird.blend",
        anim_files=[
            ("animation-bird-idle.blend", "Idle_Loop"),
            ("animation-bird-flap.blend", "Walk_Loop"),
            ("animation-bird-glide.blend", "Glide"),
        ],
        coat={
            "belly_rgb": (0.34, 0.24, 0.16), "body_rgb": (0.26, 0.18, 0.12), "back_rgb": (0.16, 0.11, 0.08),
            "roughness": 0.78, "head_white": True, "tail_white": True, "beak_rgb": (0.94, 0.72, 0.16),
        },
    )
    _build_creature(
        "model-deer.blend", "deer",
        coat={"belly_rgb": (0.86, 0.78, 0.66), "body_rgb": (0.58, 0.39, 0.24), "back_rgb": (0.34, 0.22, 0.12), "roughness": 0.80},
    )
    _build_creature(
        "model-horse.blend", "horse",
        coat={"belly_rgb": (0.56, 0.36, 0.22), "body_rgb": (0.42, 0.22, 0.12), "back_rgb": (0.14, 0.09, 0.06), "roughness": 0.72},
    )


if __name__ == "__main__":
    main()
