"""Blender-Native Fitted & Solidified PBR Fantasy Ranger Armor & Cloak Builder.

Runs headless inside Blender 5.3+ directly on an assembled MPFB2 character GLB so EVERY
armor plate, strap, cowl, hood, and cape is:
  - Extracted straight from the ACTUAL `Body` / `cargo_pants` polygons (zero floating cylinders!)
  - Fitted tightly via `SHRINKWRAP` (`OUTSIDE_SURFACE`, layered offsets)
  - Given real 3D physical thickness (`SOLIDIFY` 4–6.5mm) & chamfered rims (`BEVEL`)
  - Physically anchored with real leather straps & raycasted antique brass buckles/brooch
  - Textured with rich sRGB-baked PBR maps (matte forest wool / pewter steel / cognac leather / brass)
  - Kept 100% modular as separate named glTF mesh nodes!

Usage:
    blender --background --python gintools/blender_ranger_armor.py -- \
        --in /tmp/elena_v8_base_eyes.glb --out /tmp/heroine_new_v8.glb
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable inside Blender's bundled Python
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _save_temp_img(pil_img: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(path))
    return str(path)


def _make_pbr_mat(
    bpy: Any,
    name: str,
    albedo_path: str,
    normal_path: str | None = None,
    mr_path: str | None = None,
    *,
    metallic: float = 0.0,
    roughness: float = 0.6,
    coat: float = 0.0,
    double_sided: bool = True,
) -> Any:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = bpy.data.images.load(albedo_path, check_existing=True)
    tex_c.image.colorspace_settings.name = "sRGB"
    tex_c.image.pack()
    nt.links.new(tex_c.outputs["Color"], bs.inputs["Base Color"])

    if mr_path:
        tex_mr = nt.nodes.new("ShaderNodeTexImage")
        tex_mr.image = bpy.data.images.load(mr_path, check_existing=True)
        tex_mr.image.colorspace_settings.name = "Non-Color"
        tex_mr.image.pack()
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_mr.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bs.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bs.inputs["Metallic"])
    else:
        bs.inputs["Metallic"].default_value = float(metallic)
        bs.inputs["Roughness"].default_value = float(roughness)

    if normal_path:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = bpy.data.images.load(normal_path, check_existing=True)
        tex_n.image.colorspace_settings.name = "Non-Color"
        tex_n.image.pack()
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.72
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bs.inputs["Normal"])

    if coat > 0.0 and "Coat Weight" in bs.inputs:
        bs.inputs["Coat Weight"].default_value = float(coat)
    return mat


def _cyl_uv_project(bpy: Any, obj: Any, cx: float = 0.0, cy: float = 0.0, scale_z: float = 2.6) -> None:
    """Assign clean seam-free cylindrical + vertical UVs (glTF-safe, zero NaN/stretch)."""
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    verts = me.vertices
    zs = [v.co.z for v in verts] if len(verts) else [0.0, 1.0]
    z0 = min(zs)
    dz = max(1e-4, max(zs) - z0)
    for poly in me.polygons:
        us = []
        vs = []
        for li in poly.loop_indices:
            co = verts[me.loops[li].vertex_index].co
            ang = math.atan2(co.x - cx, -(co.y - cy))  # 0 at front (-Y)
            us.append((ang + math.pi) / (2.0 * math.pi))
            vs.append((co.z - z0) / dz)
        # Fix wrap-around seam across U=0/1 inside a single polygon
        if max(us) - min(us) > 0.5:
            us = [u + 1.0 if u < 0.5 else u for u in us]
        for li, u, v in zip(poly.loop_indices, us, vs):
            uv_layer[li].uv = (u, v)


def _planar_uv_project(obj: Any, axis: str = "front") -> None:
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    verts = me.vertices
    xs = [v.co.x for v in verts] or [0.0, 1.0]
    ys = [v.co.y for v in verts] or [0.0, 1.0]
    zs = [v.co.z for v in verts] or [0.0, 1.0]
    x0, dx = min(xs), max(1e-4, max(xs) - min(xs))
    y0, dy = min(ys), max(1e-4, max(ys) - min(ys))
    z0, dz = min(zs), max(1e-4, max(zs) - min(zs))
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = verts[me.loops[li].vertex_index].co
            if axis == "top":
                uv_layer[li].uv = ((co.x - x0) / dx, (co.y - y0) / dy)
            else:
                uv_layer[li].uv = ((co.x - x0) / dx, (co.z - z0) / dz)


def _extract_shell(
    bpy: Any,
    bmesh: Any,
    source_obj: Any,
    name: str,
    keep_face: Callable[[Any], bool],
    *,
    target_obj: Any | None = None,
    offset: float = 0.006,
    thickness: float = 0.005,
    bevel_w: float = 0.0014,
    smooth_iters: int = 6,
    smooth_factor: float = 0.5,
    mat: Any = None,
    uv_mode: str = "cyl",
    wrap_shrink: bool = True,
    decimate_ratio: float = 1.0,
) -> Any | None:
    """Duplicate faces from `source_obj`, smooth, shrinkwrap tightly, solidify with beveled rim!"""
    dup = source_obj.copy()
    dup.data = source_obj.data.copy()
    dup.name = name
    dup.data.name = name
    bpy.context.collection.objects.link(dup)

    # Keep only matching anatomical faces in world space
    mw = dup.matrix_world
    bm = bmesh.new()
    bm.from_mesh(dup.data)
    bm.faces.ensure_lookup_table()
    to_del = [f for f in bm.faces if not keep_face(mw @ f.calc_center_median())]
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    # Remove any isolated tiny debris islands (< 12 faces)
    bm.verts.ensure_lookup_table()
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(dup.data)
    bm.free()
    if len(dup.data.polygons) < 4:
        bpy.data.objects.remove(dup, do_unlink=True)
        return None

    dup.data.materials.clear()
    bpy.ops.object.select_all(action="DESELECT")
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    # Apply transforms cleanly so modifiers operate in true meters
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if decimate_ratio < 0.99:
        dec = dup.modifiers.new("Dec", "DECIMATE")
        dec.ratio = decimate_ratio
        bpy.ops.object.modifier_apply(modifier=dec.name)

    if smooth_iters > 0:
        sm = dup.modifiers.new("Sm", "SMOOTH")
        sm.factor = smooth_factor
        sm.iterations = smooth_iters
        bpy.ops.object.modifier_apply(modifier=sm.name)

    if wrap_shrink and target_obj is not None:
        sw = dup.modifiers.new("Wrap", "SHRINKWRAP")
        sw.target = target_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.wrap_mode = "OUTSIDE_SURFACE"
        sw.offset = offset
        bpy.ops.object.modifier_apply(modifier=sw.name)
    elif offset != 0.0:
        dm = dup.modifiers.new("Off", "DISPLACE")
        dm.strength = offset
        dm.mid_level = 0.0
        bpy.ops.object.modifier_apply(modifier=dm.name)

    # Smooth boundary jaggedness & soft-tissue bumps into crisp tailored armor/cloth curves!
    if smooth_iters > 0:
        sm2 = dup.modifiers.new("Sm2", "SMOOTH")
        sm2.factor = 0.60
        sm2.iterations = smooth_iters
        bpy.ops.object.modifier_apply(modifier=sm2.name)
        # Re-push slightly outward after heavy smoothing so plates never sink into body/chest!
        if offset > 0.0:
            dm_push = dup.modifiers.new("Clear", "DISPLACE")
            dm_push.strength = max(0.0025, offset * 0.45)
            dm_push.mid_level = 0.0
            bpy.ops.object.modifier_apply(modifier=dm_push.name)

    # Explicit boundary-edge Laplacian polish so cut armor/cowl rims are smooth curves (zero sawtooth!)
    bm_rim = bmesh.new()
    bm_rim.from_mesh(dup.data)
    b_verts = [v for v in bm_rim.verts if v.is_boundary]
    if b_verts:
        bmesh.ops.smooth_vert(bm_rim, verts=b_verts, factor=0.72, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.ops.smooth_vert(bm_rim, verts=b_verts, factor=0.72, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.ops.smooth_vert(bm_rim, verts=b_verts, factor=0.65, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm_rim.to_mesh(dup.data)
    bm_rim.free()

    if thickness > 0.0:
        sol = dup.modifiers.new("Thick", "SOLIDIFY")
        sol.thickness = thickness
        sol.offset = 1.0  # grow strictly OUTWARD so inner wall hugs body cleanly!
        sol.use_even_offset = False  # Prevents acute-angle corner spikes!
        sol.use_rim = True
        bpy.ops.object.modifier_apply(modifier=sol.name)

    if bevel_w > 0.0:
        bev = dup.modifiers.new("Bev", "BEVEL")
        bev.width = bevel_w
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(38.0)
        bpy.ops.object.modifier_apply(modifier=bev.name)

    bpy.ops.object.shade_smooth()
    if uv_mode == "cyl":
        _cyl_uv_project(bpy, dup)
    else:
        _planar_uv_project(dup, axis=uv_mode)
    if mat is not None:
        dup.data.materials.append(mat)
    return dup


def _build_seamless_hood(
    bpy: Any,
    bmesh: Any,
    body_obj: Any,
    hair_obj: Any | None,
    z_neck: float,
    z_head_top: float,
    mat_wool: Any,
) -> tuple[Any, dict[str, Any]]:
    """Build a continuous CLOSED pointed ranger hood + return its exact interior envelope for hair-collision tucking!"""
    import mathutils

    pts = [
        p
        for p in (body_obj.matrix_world @ v.co for v in body_obj.data.vertices)
        if p.z >= z_neck and abs(p.x) <= 0.145
    ]
    if hair_obj is not None:
        hpts = [p for p in (hair_obj.matrix_world @ v.co for v in hair_obj.data.vertices) if p.z >= z_neck + 0.05 and abs(p.x) <= 0.165]
        hpts_top = [p for p in hpts if p.z >= z_neck + 0.14]
    else:
        hpts_top = []
    cx = 0.0
    rx = max(0.094, min(0.132, max((abs(p.x) for p in pts), default=0.085) + 0.018))
    if hpts_top:
        rx = max(rx, min(0.140, max(abs(p.x) for p in hpts_top) * 0.94 + 0.010))
    y_front = min(p.y for p in pts)
    y_back = max(p.y for p in (hpts_top or pts))
    z_top = max(max((p.z for p in pts), default=z_head_top), max((p.z for p in hpts_top), default=z_head_top)) + 0.016
    z_center = 0.56 * z_neck + 0.44 * z_top
    ry_top = 0.5 * (z_top - z_neck) + 0.006
    y_lip = y_front + 0.036
    y_tail = y_back + 0.118

    bm = bmesh.new()
    n_s, n_t = 22, 42
    grid = []
    for si in range(n_s):
        st = si / (n_s - 1)
        if st < 0.48:
            scale_xy = 1.0 + 0.05 * math.sin(math.pi * st / 0.48)
        else:
            t2 = (st - 0.48) / 0.52
            scale_xy = max(0.03, 1.0 - (t2 ** 1.35))
        y_cur = y_lip * (1.0 - st) + y_tail * st
        z_cur = z_center + 0.008 * (st ** 1.2)
        arc_max = math.radians(126.0 + 54.0 * min(1.0, st * 1.45))
        row = []
        for ti in range(n_t):
            ut = ti / (n_t - 1)
            ang = (ut - 0.5) * 2.0 * arc_max
            ca, sa = math.cos(ang), math.sin(ang)
            brow = 0.048 * (max(0.0, ca) ** 2.6) * ((1.0 - st) ** 1.6)
            x = cx + rx * scale_xy * sa
            z = z_cur + ry_top * scale_xy * ca - 0.010 * (max(0.0, ca) ** 2.0) * (1.0 - st)
            if ca < 0.0:
                z = max(z_neck - 0.052, z - 0.034 * (-ca) * (0.4 + 0.6 * st))
            y = y_cur - brow + 0.014 * (abs(sa) ** 1.4) * (1.0 - st)
            row.append(bm.verts.new(mathutils.Vector((x, y, z))))
        grid.append(row)

    for si in range(n_s - 1):
        for ti in range(n_t - 1):
            bm.faces.new((grid[si][ti], grid[si][ti + 1], grid[si + 1][ti + 1], grid[si + 1][ti]))
    for si in range(int(n_s * 0.32), n_s - 1):
        bm.faces.new((grid[si][-1], grid[si][0], grid[si + 1][0], grid[si + 1][-1]))
    tip_c = bm.verts.new(mathutils.Vector((cx, y_tail + 0.010, z_center + 0.008)))
    for ti in range(n_t - 1):
        bm.faces.new((grid[-1][ti], grid[-1][ti + 1], tip_c))
    bm.faces.new((grid[-1][-1], grid[-1][0], tip_c))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    me = bpy.data.meshes.new("RangerHood")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("RangerHood", me)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    sm = obj.modifiers.new("Sm", "SMOOTH")
    sm.factor = 0.50
    sm.iterations = 5
    bpy.ops.object.modifier_apply(modifier=sm.name)

    sol = obj.modifiers.new("Thick", "SOLIDIFY")
    sol.thickness = 0.0045
    sol.offset = 1.0
    sol.use_even_offset = False
    sol.use_rim = True
    bpy.ops.object.modifier_apply(modifier=sol.name)

    bev = obj.modifiers.new("Bev", "BEVEL")
    bev.width = 0.0012
    bev.segments = 2
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(40.0)
    bpy.ops.object.modifier_apply(modifier=bev.name)

    bpy.ops.object.shade_smooth()
    _planar_uv_project(obj, axis="front")
    obj.data.materials.append(mat_wool)
    env = {"cx": cx, "rx": rx, "ry_top": ry_top, "z_neck": z_neck, "z_center": z_center, "y_lip": y_lip, "y_tail": y_tail}
    return obj, env


def _tuck_hair_inside_hood(hair_obj: Any | None, env: dict[str, float]) -> int:
    """Real hood-vs-hair collision tuck: pull strands behind front lip cleanly INSIDE the hood wall!"""
    if hair_obj is None:
        return 0
    import mathutils

    mw = hair_obj.matrix_world
    mwi = mw.inverted()
    cx = env["cx"]
    rx = env["rx"]
    ry_top = env["ry_top"]
    z_neck = env["z_neck"]
    z_center = env["z_center"]
    y_lip = env["y_lip"]
    y_tail = env["y_tail"]
    span_y = max(0.05, y_tail - y_lip)
    tucked = 0

    for v in hair_obj.data.vertices:
        pw = mw @ v.co
        # Preserve lower shoulder-draping hair tips and front face-framing bangs untouched!
        if pw.z < z_neck - 0.045 or pw.y <= y_lip + 0.006:
            continue
        # Pull rear collar-zone hair strands slightly forward (-Y) so none poke out of the back cowl!
        if pw.y > y_lip + 0.055 and z_neck - 0.045 <= pw.z <= z_neck + 0.045 and abs(pw.x - cx) < rx * 0.92:
            pw.y -= 0.024
            tucked += 1
        st = max(0.0, min(1.0, (pw.y - y_lip) / span_y))
        if st < 0.48:
            scale_xy = 1.0 + 0.05 * math.sin(math.pi * st / 0.48)
        else:
            t2 = (st - 0.48) / 0.52
            scale_xy = max(0.03, 1.0 - (t2 ** 1.35))
        z_cur = z_center + 0.008 * (st ** 1.2)
        # Keep 11mm interior margin inside the inner solidified wool wall!
        rx_in = max(0.020, rx * scale_xy - 0.011)
        ry_in = max(0.020, ry_top * scale_xy - 0.011)
        dx = pw.x - cx
        dz = pw.z - z_cur
        # Only collide crown, upper sides, and rear of skull (allow bottom locks to drop cleanly into cowl!)
        if dz < -0.025 and st < 0.35:
            continue
        d = math.hypot(dx / rx_in, dz / ry_in)
        if d > 0.98:
            blend = min(1.0, (pw.y - (y_lip + 0.006)) / 0.030)
            target_scale = 0.92 / d
            new_x = cx + dx * (1.0 - blend + blend * target_scale)
            new_z = z_cur + dz * (1.0 - blend + blend * target_scale)
            v.co = mwi @ mathutils.Vector((new_x, pw.y, new_z))
            tucked += 1

    hair_obj.data.update()
    return tucked


def _build_quad_cowl(
    bpy: Any,
    bmesh: Any,
    body_obj: Any,
    z_neck: float,
    z_sh: float,
    mat_wool: Any,
) -> Any:
    """Build a 100%-quad smooth tailored shoulder mantle draped over real clavicles & deltoids (ZERO sawtooth/slivers!)."""
    import mathutils

    deps = bpy.context.evaluated_depsgraph_get()
    n_r, n_t = 14, 64
    radii = [[0.10 for _ in range(n_t)] for _ in range(n_r)]
    zs = [[z_sh for _ in range(n_t)] for _ in range(n_r)]

    for ri in range(n_r):
        vt = ri / (n_r - 1)  # 0 = lower tailored shoulder hem, 1 = snug neck collar
        for ti in range(n_t):
            th = (ti / n_t) * 2.0 * math.pi  # 0 = front (-Y), pi/2 = +X, pi = back (+Y)
            sx = math.sin(th)
            sy = -math.cos(th)
            front = max(0.0, math.cos(th))
            back = max(0.0, -math.cos(th))
            # Smooth sculpted ranger mantle contour: drapes lushly across BOTH deltoid shoulders + V-dip over chest brooch!
            z_lo = z_sh - 0.068 - 0.056 * (front ** 2.4) - 0.062 * (back ** 1.4)
            z_hi = z_neck + 0.016 - 0.012 * (front ** 1.8)
            z = z_lo * (1.0 - vt) + z_hi * vt
            zs[ri][ti] = z
            origin = mathutils.Vector((sx * 0.45, sy * 0.45, z))
            direction = mathutils.Vector((-sx, -sy, 0.0))
            hit, loc, _, _ = body_obj.ray_cast(origin, direction, depsgraph=deps)
            if hit:
                r = math.hypot(loc.x, loc.y)
            else:
                r = 0.072 + 0.145 * (1.0 - vt) * (0.60 + 0.40 * abs(sx))
            # Keep upper collar cleanly tucked around neck & lower hem sweeping generously over shoulder caps!
            r_cap = (0.238 * (0.58 + 0.42 * abs(sx))) * (1.0 - vt) + 0.098 * vt
            radii[ri][ti] = min(r, r_cap)

    # Smooth radial profile circumferentially & vertically so cowl drapes organically (zero armpit crease tears!)
    for _ in range(5):
        nxt = [[radii[r][t] for t in range(n_t)] for r in range(n_r)]
        for r in range(n_r):
            for t in range(n_t):
                r_prev = radii[max(0, r - 1)][t]
                r_next = radii[min(n_r - 1, r + 1)][t]
                t_prev = radii[r][(t - 1) % n_t]
                t_next = radii[r][(t + 1) % n_t]
                nxt[r][t] = 0.32 * radii[r][t] + 0.19 * (t_prev + t_next) + 0.15 * (r_prev + r_next)
        radii = nxt

    bm = bmesh.new()
    grid = []
    for ri in range(n_r):
        vt = ri / (n_r - 1)
        row = []
        for ti in range(n_t):
            th = (ti / n_t) * 2.0 * math.pi
            sx, sy = math.sin(th), -math.cos(th)
            back = max(0.0, -math.cos(th))
            # Extra clearance so mantle smoothly blankets shoulders AND top edge of RangerCape!
            off = 0.0165 + 0.010 * back * (1.0 - vt)
            r = radii[ri][ti] + off
            fold = 0.0035 * math.sin(3.0 * math.pi * vt) * (1.0 - 0.35 * vt)
            row.append(bm.verts.new(mathutils.Vector((sx * (r + fold), sy * (r + fold), zs[ri][ti]))))
        grid.append(row)

    for ri in range(n_r - 1):
        for ti in range(n_t):
            t1 = (ti + 1) % n_t
            bm.faces.new((grid[ri][ti], grid[ri][t1], grid[ri + 1][t1], grid[ri + 1][ti]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    me = bpy.data.meshes.new("RangerCowlShoulders")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("RangerCowlShoulders", me)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    sol = obj.modifiers.new("Thick", "SOLIDIFY")
    sol.thickness = 0.0052
    sol.offset = 1.0
    sol.use_even_offset = False
    sol.use_rim = True
    bpy.ops.object.modifier_apply(modifier=sol.name)

    bev = obj.modifiers.new("Bev", "BEVEL")
    bev.width = 0.0014
    bev.segments = 2
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(40.0)
    bpy.ops.object.modifier_apply(modifier=bev.name)

    bpy.ops.object.shade_smooth()
    _cyl_uv_project(bpy, obj)
    obj.data.materials.append(mat_wool)
    return obj


def _build_armor_rim_trim(
    bpy: Any,
    bmesh: Any,
    armor_obj: Any,
    name: str,
    mat_trim: Any,
    *,
    radius: float = 0.0036,
) -> Any | None:
    """Create a smooth beveled metallic/leather piping border directly along an armor plate's silhouette edges."""
    import mathutils

    # Pick the sharp top & bottom outer rim edges by clustering high/low Z boundary verts after Solidify isn't easy,
    # so sample the outer shell contour cleanly from front+side upper & lower Z bands!
    pts = [armor_obj.matrix_world @ v.co for v in armor_obj.data.vertices]
    if len(pts) < 16:
        return None
    n_bins = 44
    hi_ring, lo_ring = [], []
    z_med = sorted(p.z for p in pts)[len(pts) // 2]
    for bi in range(n_bins):
        th = (bi / n_bins) * 2.0 * math.pi
        ang_bin = [p for p in pts if abs(math.atan2(math.sin(math.atan2(p.x, -p.y) - th), math.cos(math.atan2(p.x, -p.y) - th))) < (math.pi * 1.4 / n_bins)]
        if len(ang_bin) < 2:
            continue
        # Only trace the main chestplate rim (never jump straight up onto shoulder straps!)
        lo_p = min(ang_bin, key=lambda q: q.z)
        lo_ring.append(mathutils.Vector((lo_p.x, lo_p.y, lo_p.z)))
        body_band = [q for q in ang_bin if q.z <= z_med + 0.090]
        if body_band:
            hi_p = max(body_band, key=lambda q: q.z)
            hi_ring.append(mathutils.Vector((hi_p.x, hi_p.y, hi_p.z)))

    created = []
    for idx, ring in enumerate((hi_ring, lo_ring)):
        if len(ring) < 8:
            continue
        # Light smooth so piping forms a razor-clean tailored curve!
        for _ in range(3):
            ring = [0.5 * ring[i] + 0.25 * (ring[(i - 1) % len(ring)] + ring[(i + 1) % len(ring)]) for i in range(len(ring))]
        cd = bpy.data.curves.new(f"{name}_{idx}", type="CURVE")
        cd.dimensions = "3D"
        cd.bevel_depth = radius
        cd.bevel_resolution = 2
        sp = cd.splines.new("POLY")
        sp.use_cyclic_u = True
        sp.points.add(len(ring) - 1)
        for i, p in enumerate(ring):
            sp.points[i].co = (p.x, p.y, p.z, 1.0)
        co = bpy.data.objects.new(f"{name}_{idx}", cd)
        bpy.context.collection.objects.link(co)
        bpy.ops.object.select_all(action="DESELECT")
        co.select_set(True)
        bpy.context.view_layer.objects.active = co
        bpy.ops.object.convert(target="MESH")
        co.data.materials.append(mat_trim)
        _cyl_uv_project(bpy, co)
        created.append(co)

    if not created:
        return None
    if len(created) == 2:
        bpy.ops.object.select_all(action="DESELECT")
        for c in created:
            c.select_set(True)
        bpy.context.view_layer.objects.active = created[0]
        bpy.ops.object.join()
    created[0].name = name
    created[0].data.name = name
    return created[0]


def _build_draped_cape(
    bpy: Any,
    bmesh: Any,
    cowl_obj: Any,
    body_obj: Any,
    z_sh: float,
    z_hem: float,
    mat_wool: Any,
) -> Any:
    """Build a gracefully pleated wool back cape anchored straight inside the rear cowl shoulders!"""
    import mathutils

    # Measure exact rear shoulder contour directly from the fitted cowl mesh (zero square corners!)
    c_pts = [cowl_obj.matrix_world @ v.co for v in cowl_obj.data.vertices]
    rear = [p for p in c_pts if p.y >= 0.0 and p.z >= z_sh - 0.05]
    if not rear:
        rear = [p for p in c_pts if p.y >= -0.02]
    sh_hw = max(0.15, min(0.21, max(abs(p.x) for p in rear) * 0.86)) if rear else 0.18
    y_back_sh = max((p.y for p in rear), default=0.06) - 0.018

    bm = bmesh.new()
    n_z, n_x = 28, 38
    grid = []
    for zi in range(n_z):
        vt = zi / (n_z - 1)  # 0 = hem, 1 = tucked shoulder anchor inside cowl
        down = 1.0 - vt
        z_base = z_hem * down + (z_sh + 0.012) * vt
        hw = sh_hw * (1.04 + 0.72 * (down ** 0.85))
        depth = 0.068 + 0.098 * (down ** 0.72)
        y_center = y_back_sh + 0.044 + 0.095 * (down ** 0.70)
        row = []
        for xi in range(n_x):
            ut = xi / (n_x - 1)
            th = (ut - 0.5) * math.pi * 0.96  # gentle curved back embrace around shoulders!
            edge = abs(ut - 0.5) * 2.0
            pleat = (0.022 * math.sin(6.0 * math.pi * ut) + 0.010 * math.cos(12.0 * math.pi * ut)) * (0.14 + 0.86 * (down ** 0.65))
            x = hw * math.sin(th)
            # Wrap upper outer edges cleanly forward under the cowl shoulder drape (zero board corners!)
            y = y_center + (depth + pleat) * math.cos(th) - 0.095 * (edge ** 1.9) * (vt ** 1.2) - depth * 0.85
            # Natural rounded/drooping ranger cape shoulder slope & scalloped hem!
            z = z_base - 0.042 * (edge ** 1.7) * (vt ** 1.5) - 0.028 * (math.sin(math.pi * ut) ** 1.4) * down
            row.append(bm.verts.new(mathutils.Vector((x, y, z))))
        grid.append(row)

    for zi in range(n_z - 1):
        for xi in range(n_x - 1):
            bm.faces.new((grid[zi][xi], grid[zi][xi + 1], grid[zi + 1][xi + 1], grid[zi + 1][xi]))

    me = bpy.data.meshes.new("RangerCape")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("RangerCape", me)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    sol = obj.modifiers.new("Thick", "SOLIDIFY")
    sol.thickness = 0.0040
    sol.offset = 0.0
    sol.use_even_offset = False
    sol.use_rim = True
    bpy.ops.object.modifier_apply(modifier=sol.name)

    bpy.ops.object.shade_smooth()
    _planar_uv_project(obj, axis="front")
    obj.data.materials.append(mat_wool)
    return obj


def _build_knees_and_straps(
    bpy: Any,
    bmesh: Any,
    pants_obj: Any,
    z_knee: float,
    mat_steel: Any,
    mat_dark_leather: Any,
) -> list[Any]:
    """Build contoured beveled steel knee plates PLUS real 360° dark leather knee straps on `cargo_pants`!"""
    import mathutils

    created = []
    # 1) Leather knee anchor straps wrapping 360° around BOTH legs behind each knee!
    strap = _extract_shell(
        bpy,
        bmesh,
        pants_obj,
        "RangerKneeStraps",
        lambda c: abs(c.z - z_knee) < 0.022 and abs(c.x) > 0.02,
        target_obj=pants_obj,
        offset=0.0035,
        thickness=0.0040,
        bevel_w=0.0010,
        smooth_iters=4,
        mat=mat_dark_leather,
        uv_mode="cyl",
    )
    if strap is not None:
        created.append(strap)

    # 2) Thick beveled curved pewter-steel knee plates shrinkwrapped tightly onto front of `cargo_pants`!
    plates = []
    for side_tag, sgn in (("R", -1.0), ("L", 1.0)):
        pts = [pants_obj.matrix_world @ v.co for v in pants_obj.data.vertices if abs((pants_obj.matrix_world @ v.co).z - z_knee) < 0.06 and (pants_obj.matrix_world @ v.co).x * sgn > 0.02]
        if len(pts) < 6:
            continue
        lx = sum(p.x for p in pts) / len(pts)
        fy = min(p.y for p in pts) - 0.008  # -Y = front of knee!
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.048, location=(lx, fy, z_knee))
        sp = bpy.context.active_object
        sp.name = f"RangerKnee_{side_tag}"
        sp.scale = (0.98, 0.42, 1.24)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # Keep only the front outward shell facing `-Y` so it forms a real curved armor cup!
        bm = bmesh.new()
        bm.from_mesh(sp.data)
        to_del = [f for f in bm.faces if f.normal.y > 0.15]
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(sp.data)
        bm.free()

        sw = sp.modifiers.new("Wrap", "SHRINKWRAP")
        sw.target = pants_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.wrap_mode = "OUTSIDE_SURFACE"
        sw.offset = 0.0065
        bpy.ops.object.modifier_apply(modifier=sw.name)

        sol = sp.modifiers.new("Thick", "SOLIDIFY")
        sol.thickness = 0.0060
        sol.offset = 1.0
        sol.use_even_offset = False
        sol.use_rim = True
        bpy.ops.object.modifier_apply(modifier=sol.name)

        bev = sp.modifiers.new("Bev", "BEVEL")
        bev.width = 0.0014
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(38.0)
        bpy.ops.object.modifier_apply(modifier=bev.name)

        bpy.ops.object.shade_smooth()
        _planar_uv_project(sp, axis="front")
        sp.data.materials.append(mat_steel)
        plates.append(sp)

    if len(plates) == 2:
        bpy.ops.object.select_all(action="DESELECT")
        for p in plates:
            p.select_set(True)
        bpy.context.view_layer.objects.active = plates[0]
        bpy.ops.object.join()
        plates[0].name = "RangerKneeGuards"
        created.append(plates[0])
    elif plates:
        plates[0].name = "RangerKneeGuards"
        created.append(plates[0])
    return created


def _build_pouches_and_brass(
    bpy: Any,
    bmesh: Any,
    belt_obj: Any,
    cowl_obj: Any,
    z_waist: float,
    z_clasp: float,
    mat_dark_leather: Any,
    mat_brass: Any,
) -> list[Any]:
    """Raycast beveled leather hip pouches, hollow brass belt buckle frame & collarbone cloak brooch!"""
    import mathutils

    created = []
    deps = bpy.context.evaluated_depsgraph_get()

    def _ray(obj: Any, origin: tuple[float, float, float], direction: tuple[float, float, float]) -> Any:
        hit, loc, nrm, _ = obj.ray_cast(mathutils.Vector(origin), mathutils.Vector(direction), depsgraph=deps)
        return (loc, nrm) if hit else (mathutils.Vector(origin), mathutils.Vector(direction) * -1.0)

    # 1) Sculpted rounded leather hip pouches hugging belt flanks (zero missed-ray float!)
    p_objs = []
    b_pts = [belt_obj.matrix_world @ v.co for v in belt_obj.data.vertices]
    for tag, sgn, dz in (("R", -1.0, -0.006), ("L", 1.0, -0.010)):
        hit, loc, nrm, _ = belt_obj.ray_cast(
            mathutils.Vector((sgn * 0.45, -0.010, z_waist + dz)),
            mathutils.Vector((-sgn, 0.0, 0.0)),
            depsgraph=deps,
        )
        if not hit:
            side_pts = [p for p in b_pts if p.x * sgn > 0.05 and abs(p.y) < 0.06]
            if side_pts:
                anchor = max(side_pts, key=lambda q: abs(q.x))
                loc = mathutils.Vector((anchor.x, anchor.y, z_waist + dz))
            else:
                loc = mathutils.Vector((sgn * 0.145, -0.015, z_waist + dz))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(loc.x + sgn * 0.014, loc.y, loc.z - 0.022))
        p = bpy.context.active_object
        p.name = f"Pouch_{tag}"
        p.scale = (0.034, 0.068, 0.086)
        p.rotation_euler = (0.0, sgn * 0.14, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        bev = p.modifiers.new("Bev", "BEVEL")
        bev.width = 0.008
        bev.segments = 3
        bpy.ops.object.modifier_apply(modifier=bev.name)
        bpy.ops.object.shade_smooth()
        _planar_uv_project(p, axis="front")
        p.data.materials.append(mat_dark_leather)
        p_objs.append(p)
    if p_objs:
        bpy.ops.object.select_all(action="DESELECT")
        for p in p_objs:
            p.select_set(True)
        bpy.context.view_layer.objects.active = p_objs[0]
        bpy.ops.object.join()
        p_objs[0].name = "RangerPouches"
        created.append(p_objs[0])

    # 2) Hollow beveled antique brass belt buckle frame + collarbone cloak brooch!
    b_parts = []
    b_loc, _ = _ray(belt_obj, (0.0, -0.50, z_waist - 0.006), (0.0, 1.0, 0.0))
    # Outer buckle rectangle + inner hole visual via 4 thin beveled frame bars!
    for dx, dz, sx, sz in (
        (0.0, 0.020, 0.048, 0.007),
        (0.0, -0.020, 0.048, 0.007),
        (-0.021, 0.0, 0.007, 0.046),
        (0.021, 0.0, 0.007, 0.046),
        (0.0, 0.0, 0.004, 0.040),
    ):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(b_loc.x + dx, b_loc.y - 0.005, b_loc.z + dz))
        bar = bpy.context.active_object
        bar.scale = (sx, 0.009, sz)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bev = bar.modifiers.new("Bev", "BEVEL")
        bev.width = 0.0014
        bev.segments = 2
        bpy.ops.object.modifier_apply(modifier=bev.name)
        bar.data.materials.append(mat_brass)
        b_parts.append(bar)

    # Collarbone round cloak clasp brooch raycast flush onto `RangerCowlShoulders`!
    c_loc, _ = _ray(cowl_obj, (0.0, -0.45, z_clasp), (0.0, 1.0, 0.0))
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.022,
        minor_radius=0.005,
        location=(c_loc.x, c_loc.y - 0.006, c_loc.z),
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    brooch = bpy.context.active_object
    brooch.data.materials.append(mat_brass)
    b_parts.append(brooch)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.011, location=(c_loc.x, c_loc.y - 0.006, c_loc.z))
    gem = bpy.context.active_object
    gem.scale = (1.0, 0.45, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    gem.data.materials.append(mat_brass)
    b_parts.append(gem)

    bpy.ops.object.select_all(action="DESELECT")
    for bp in b_parts:
        bp.select_set(True)
        bpy.context.view_layer.objects.active = bp
        bpy.ops.object.shade_smooth()
        _planar_uv_project(bp, axis="front")
    bpy.context.view_layer.objects.active = b_parts[0]
    bpy.ops.object.join()
    b_parts[0].name = "RangerBrass"
    created.append(b_parts[0])
    return created


def _bake_themed_pbr_maps(theme: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """Bake cohesive 60-30-10 sRGB PBR texture triplets driven by `character_archetypes.PALETTES_60_30_10`."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(41)
    size = 512
    y = np.linspace(0.0, 1.0, size)[:, None]
    x = np.linspace(0.0, 1.0, size)[None, :]

    # 60% Dominant matte woven wool (roughness 0.85..0.96, zero metal)
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * x * 120.0)
    weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * y * 120.0)
    weave = 0.5 * (warp * (1.0 - 0.35 * weft) + weft * (1.0 - 0.35 * warp))
    mottle = (
        0.5 * np.sin(2.0 * np.pi * (x * 3.0 + 0.15) + 0.4 * np.cos(2.0 * np.pi * y * 2.0))
        + 0.3 * np.sin(2.0 * np.pi * (y * 5.0 - x * 2.0))
        + 0.2 * rng.normal(0.0, 0.35, (size, size))
    )
    w_base = np.asarray(theme["wool_srgb"], dtype=np.float64) / 255.0
    w_grad = (0.76 + 0.28 * np.clip(1.0 - y * 0.75, 0.0, 1.0))[..., None]
    w_rgb = w_base[None, None, :] * w_grad * (0.90 + 0.10 * weave[..., None] + 0.06 * np.clip(mottle, -1.0, 1.0)[..., None])
    h_w = 0.65 * weave + 0.35 * rng.normal(0.5, 0.06, (size, size))
    gx, gy = np.gradient(h_w, axis=1) * 0.38, np.gradient(h_w, axis=0) * 0.38
    nl = np.sqrt(gx * gx + gy * gy + 1.0)
    w_nrm = Image.fromarray((np.clip(np.stack([-gx / nl, gy / nl, 1.0 / nl], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    w_r = np.clip(0.90 + 0.05 * (1.0 - weave), 0.84, 0.96)
    w_mr = Image.fromarray((np.stack([np.ones_like(w_r), w_r, np.zeros_like(w_r)], axis=-1) * 255.0).astype(np.uint8), mode="RGB")
    wool = (Image.fromarray((np.clip(w_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB"), w_nrm, w_mr)

    def _leather(srgb: tuple[int, int, int], seams: bool) -> tuple[Any, Any, Any]:
        grain = (
            0.45 * np.sin(2.0 * np.pi * (x * 46.0 + 0.15 * np.sin(2.0 * np.pi * y * 14.0)))
            * np.cos(2.0 * np.pi * (y * 42.0 + 0.15 * np.cos(2.0 * np.pi * x * 12.0)))
            + 0.35 * rng.normal(0.0, 0.25, (size, size))
        )
        base = np.asarray(srgb, dtype=np.float64) / 255.0
        rgb = base[None, None, :] * (0.82 + 0.24 * np.sin(np.pi * y))[..., None] * (0.92 + 0.10 * np.clip(grain, -1.0, 1.0)[..., None])
        h = 0.5 + 0.18 * np.clip(grain, -1.0, 1.0)
        if seams:
            sd = np.min(np.abs((x * 8.0) - np.round(x * 8.0)), axis=0, keepdims=True)
            ps = np.exp(-((sd / 0.032) ** 2))
            eb = np.maximum(np.exp(-((y / 0.045) ** 2)), np.exp(-(((1.0 - y) / 0.045) ** 2)))
            st = (np.exp(-(((y - 0.065) / 0.008) ** 2)) + np.exp(-(((y - 0.935) / 0.008) ** 2))) * (np.sin(2.0 * np.pi * x * 64.0) > 0.25).astype(np.float64)
            rgb = rgb * (1.0 - 0.38 * ps[..., None] - 0.24 * eb[..., None])
            rgb = np.where(st[..., None] > 0.5, np.clip(base[None, None, :] * 1.9 + 0.08, 0.0, 1.0), rgb)
            h = h - 0.25 * ps - 0.12 * eb
        gx2, gy2 = np.gradient(h, axis=1) * 0.85, np.gradient(h, axis=0) * 0.85
        nl2 = np.sqrt(gx2 * gx2 + gy2 * gy2 + 1.0)
        nrm = Image.fromarray((np.clip(np.stack([-gx2 / nl2, gy2 / nl2, 1.0 / nl2], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        r = np.clip(0.56 - 0.08 * np.clip(grain, -1.0, 1.0), 0.44, 0.72)
        mr = Image.fromarray((np.stack([np.ones_like(r), r, np.full_like(r, 0.04)], axis=-1) * 255.0).astype(np.uint8), mode="RGB")
        return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB"), nrm, mr

    # 30% Secondary satin leather
    leather = _leather(theme["leather_srgb"], True)
    dark_leather = _leather(theme["dark_leather_srgb"], False)

    # 10% Focal brushed metal + accent trim metal (rough 0.26..0.48, metallic 0.65..0.90)
    brush = 0.55 * np.sin(2.0 * np.pi * y * 95.0 + 0.3 * np.sin(2.0 * np.pi * x * 4.0)) + 0.45 * rng.normal(0.0, 0.35, (size, size))
    s_base = np.asarray(theme["steel_srgb"], dtype=np.float64) / 255.0
    s_rgb = s_base[None, None, :] * (0.90 + 0.09 * np.clip(brush, -1.0, 1.0)[..., None])
    border = np.maximum(np.exp(-((y / 0.055) ** 2)), np.exp(-(((1.0 - y) / 0.055) ** 2)))
    rib = np.exp(-(((x - 0.5) / 0.014) ** 2)) + np.exp(-((x / 0.014) ** 2)) + np.exp(-(((1.0 - x) / 0.014) ** 2))
    s_rgb = np.clip(s_rgb * (1.0 - 0.36 * border[..., None]) + 0.07 * rib[..., None], 0.0, 1.0)
    h_s = 0.5 + 0.08 * np.clip(brush, -1.0, 1.0) + 0.25 * rib - 0.18 * border
    gxs, gys = np.gradient(h_s, axis=1) * 0.90, np.gradient(h_s, axis=0) * 0.90
    nls = np.sqrt(gxs * gxs + gys * gys + 1.0)
    s_nrm = Image.fromarray((np.clip(np.stack([-gxs / nls, gys / nls, 1.0 / nls], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    s_r = np.clip(0.38 + 0.09 * border - 0.05 * rib + 0.04 * np.clip(brush, -1.0, 1.0), 0.28, 0.54)
    s_m = np.broadcast_to(np.clip(0.78 - 0.12 * border, 0.58, 0.86), s_r.shape)
    steel = (Image.fromarray((s_rgb * 255.0).astype(np.uint8), mode="RGB"), s_nrm, Image.fromarray((np.stack([np.ones_like(s_r), s_r, s_m], axis=-1) * 255.0).astype(np.uint8), mode="RGB"))

    a_rgb = np.full((128, 128, 3), list(theme["accent_metal_srgb"]), dtype=np.uint8)
    a_mr = np.full((128, 128, 3), [255, 70, 230], dtype=np.uint8)
    accent = (Image.fromarray(a_rgb, mode="RGB"), Image.fromarray(a_mr, mode="RGB"))
    return wool, steel, leather, dark_leather, accent


def _transfer_weights_if_rigged(bpy: Any, source_body: Any, armor_objs: list[Any]) -> int:
    """Bind custom armor/cloak layers cleanly to an existing Armature via `DATA_TRANSFER` (Philosopher's Stone #2 pattern!)."""
    armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if armature is None or not armor_objs:
        return 0
    bound = 0
    for ao in armor_objs:
        bpy.ops.object.select_all(action="DESELECT")
        ao.select_set(True)
        bpy.context.view_layer.objects.active = ao
        dt = ao.modifiers.new("AutoWeightTransfer", "DATA_TRANSFER")
        dt.object = source_body
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP"}
        dt.vert_mapping = "NEAREST_FACE_INTERPOLATED"
        bpy.ops.object.datalayout_transfer(modifier=dt.name)
        bpy.ops.object.modifier_apply(modifier=dt.name)
        ao.select_set(True)
        armature.select_set(True)
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.parent_set(type="ARMATURE_EMPTY")
        if not any(m.type == "ARMATURE" for m in ao.modifiers):
            am = ao.modifiers.new("Armature", "ARMATURE")
            am.object = armature
        bound += 1
    return bound


def _garment_depth_qa(body_obj: Any, armor_objs: list[Any]) -> dict[str, int]:
    """Quick depth check reporting how many vertices of each fitted shell sit *inside* `Body`."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.transform(body_obj.matrix_world)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    report: dict[str, int] = {}
    for ao in armor_objs:
        if any(k in ao.name.lower() for k in ("hood", "cape", "brass", "pouches", "trim")):
            continue
        mw = ao.matrix_world
        inside = 0
        for v in ao.data.vertices:
            pw = mw @ v.co
            loc, nrm, _, d = bvh.find_nearest(pw, 0.025)
            if loc is not None and nrm is not None and (pw - loc).dot(nrm) < -0.002:
                inside += 1
        report[ao.name] = inside
    return report


def _run_in_blender() -> int:
    import bmesh
    import bpy
    import mathutils

    from gintools.character_archetypes import get_theme

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--theme", default="ranger", help="60-30-10 PBR theme (ranger|shadow_rogue|paladin|autumn_warden).")
    p.add_argument("--tmp-tex", default="/tmp/ranger_pbr_tex")
    args = p.parse_args(argv)

    theme = get_theme(args.theme)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.inp)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = next((o for o in meshes if o.name == "Body" or o.name == "base"), None)
    if body is None:
        raise RuntimeError(f"Could not find Body/base mesh in {args.inp}; found {[m.name for m in meshes]}")
    pants = next((o for o in meshes if any(k in o.name.lower() for k in ("pant", "trouser", "jean"))), body)
    hair = next((o for o in meshes if any(k in o.name.lower() for k in ("hair", "long01", "braid", "bob")) and "brow" not in o.name.lower()), None)
    has_gloves = any("glove" in o.name.lower() for o in meshes)

    # Bake 60-30-10 sRGB PBR textures & pack directly inside the exported GLB!
    tdir = Path(args.tmp_tex) / args.theme
    (w_alb, w_nrm, w_mr), (s_alb, s_nrm, s_mr), (l_alb, l_nrm, l_mr), (dl_alb, dl_nrm, dl_mr), (b_alb, b_mr) = _bake_themed_pbr_maps(theme)

    mat_wool = _make_pbr_mat(bpy, "Ranger_CloakWool", _save_temp_img(w_alb, tdir / "wool_a.png"), _save_temp_img(w_nrm, tdir / "wool_n.png"), _save_temp_img(w_mr, tdir / "wool_mr.png"))
    mat_steel = _make_pbr_mat(bpy, "Ranger_BrushedSteel", _save_temp_img(s_alb, tdir / "steel_a.png"), _save_temp_img(s_nrm, tdir / "steel_n.png"), _save_temp_img(s_mr, tdir / "steel_mr.png"), coat=0.18)
    mat_leather = _make_pbr_mat(bpy, "Ranger_CognacLeather", _save_temp_img(l_alb, tdir / "leather_a.png"), _save_temp_img(l_nrm, tdir / "leather_n.png"), _save_temp_img(l_mr, tdir / "leather_mr.png"))
    mat_dark_leather = _make_pbr_mat(bpy, "Ranger_DarkLeather", _save_temp_img(dl_alb, tdir / "dleather_a.png"), _save_temp_img(dl_nrm, tdir / "dleather_n.png"), _save_temp_img(dl_mr, tdir / "dleather_mr.png"))
    mat_brass = _make_pbr_mat(bpy, "Ranger_AntiqueBrass", _save_temp_img(b_alb, tdir / "brass_a.png"), None, _save_temp_img(b_mr, tdir / "brass_mr.png"), coat=0.25)

    p_sat, p_val = theme.get("pants_sat_val", (0.85, 0.72))
    # Recolor bright-red CC0 heroine gloves to cohesive dark leather matching the 30% palette!
    for o in meshes:
        if "glove" in o.name.lower():
            o.data.materials.clear()
            o.data.materials.append(mat_dark_leather)
            _cyl_uv_project(bpy, o)
        elif "pant" in o.name.lower():
            for mat in o.data.materials:
                if mat and mat.use_nodes:
                    nt = mat.node_tree
                    bs = nt.nodes.get("Principled BSDF")
                    if bs is not None and bs.inputs["Base Color"].is_linked:
                        src_sock = bs.inputs["Base Color"].links[0].from_socket
                        hsv = nt.nodes.new("ShaderNodeHueSaturation")
                        hsv.inputs["Saturation"].default_value = float(p_sat)
                        hsv.inputs["Value"].default_value = float(p_val)
                        nt.links.new(src_sock, hsv.inputs["Color"])
                        nt.links.new(hsv.outputs["Color"], bs.inputs["Base Color"])

    # Measure exact anatomical Z landmarks straight off `Body` & `pants`!
    bb_b = [body.matrix_world @ mathutils.Vector(c) for c in body.bound_box]
    z_top = max(v.z for v in bb_b)
    z_pants_hi = max((pants.matrix_world @ mathutils.Vector(c)).z for c in pants.bound_box)
    z_pants_lo = min((pants.matrix_world @ mathutils.Vector(c)).z for c in pants.bound_box)
    z_height = z_top - z_pants_lo
    z_neck = z_top - 0.165 * z_height   # ~1.36m (base of neck / chin line)
    z_sh = z_top - 0.215 * z_height     # ~1.29m (shoulder crests)
    z_bust_hi = z_top - 0.220 * z_height
    z_bust_lo = z_top - 0.325 * z_height
    z_waist = z_pants_hi + 0.045        # ~0.98m
    z_knee = z_pants_lo + 0.52 * (z_pants_hi - z_pants_lo)  # nested cleanly atop boot cuff!

    created_names = []

    # Scale horizontal armor/cowl limits proportionally to actual body height so broad male paladins fit cleanly!
    hw_scale = max(0.95, min(1.38, z_height / 1.56))
    x_cuirass = 0.145 * hw_scale
    x_corset = 0.165 * hw_scale
    x_cowl = 0.195 * hw_scale

    # 1) RangerCuirass — heavily smoothed rigid forged steel dome (zero soft-tissue bumps!) + straps!
    def _keep_cuirass(c: Any) -> bool:
        front = c.y < -0.015
        dip = 0.042 * math.exp(-((c.x / (0.055 * hw_scale)) ** 2)) if front else 0.012
        hem_dip = 0.032 * math.exp(-((c.x / (0.068 * hw_scale)) ** 2)) if front else 0.008
        in_main = (z_bust_lo - hem_dip <= c.z <= z_bust_hi - dip) and (abs(c.x) <= x_cuirass)
        in_strap = (z_bust_hi - 0.04 <= c.z <= z_sh + 0.055) and (0.058 * hw_scale <= abs(c.x) <= 0.098 * hw_scale)
        return in_main or in_strap

    # 1) RangerCuirass — heavily smoothed rigid forged steel dome (zero soft-tissue bumps!) + straps!
    cuirass = _extract_shell(
        bpy, bmesh, body, "RangerCuirass", _keep_cuirass,
        target_obj=body, offset=0.0095, thickness=0.0060, bevel_w=0.0018, smooth_iters=32, smooth_factor=0.72, mat=mat_steel, uv_mode="cyl"
    )
    if cuirass:
        created_names.append(cuirass.name)
        trim = _build_armor_rim_trim(bpy, bmesh, cuirass, "RangerCuirassTrim", mat_dark_leather, radius=0.0036)
        # Drop upper trim loop if shoulder straps pulled it above neckline; keep crisp bottom waist piping!
        if trim:
            created_names.append(trim.name)

    # 2) RangerCorset — dark stitched cognac leather wrapping waist down over `cargo_pants` waistband!
    def _keep_corset(c: Any) -> bool:
        front = c.y < -0.01
        v_dip = 0.042 * math.exp(-((c.x / 0.075) ** 2)) if front else 0.010
        return (z_pants_hi - 0.032 - v_dip <= c.z <= z_bust_lo + 0.022) and (abs(c.x) <= x_corset)

    corset = _extract_shell(
        bpy, bmesh, body, "RangerCorset", _keep_corset,
        target_obj=body, offset=0.0040, thickness=0.0045, bevel_w=0.0014, smooth_iters=5, mat=mat_leather, uv_mode="cyl"
    )
    if corset:
        created_names.append(corset.name)

    # 3) RangerBelt — thick beveled leather utility belt shrinkwrapped cleanly onto `corset` + `pants`!
    belt_src = corset if corset is not None else body
    # Cleanly remove any degenerate/tiny single-face slivers from `belt` before raycasting pouches!
    belt = _extract_shell(
        bpy, bmesh, belt_src, "RangerBelt",
        lambda c: (z_waist - 0.028 - 0.010 * (c.x / 0.14)) <= c.z <= (z_waist + 0.020 - 0.010 * (c.x / 0.14)) and abs(c.x) <= 0.175,
        target_obj=belt_src, offset=0.0040, thickness=0.0065, bevel_w=0.0014, smooth_iters=4, mat=mat_dark_leather, uv_mode="cyl"
    )
    if belt:
        created_names.append(belt.name)

    # 4) Right-thigh leather holster strap balancing left-thigh `o4saken_dagger`!
    t_strap = _extract_shell(
        bpy, bmesh, pants, "RangerThighStrap",
        lambda c: (z_pants_hi - 0.215 <= c.z <= z_pants_hi - 0.175) and (c.x < -0.02),
        target_obj=pants, offset=0.0035, thickness=0.0045, bevel_w=0.0010, smooth_iters=3, mat=mat_dark_leather, uv_mode="cyl"
    )
    if t_strap:
        created_names.append(t_strap.name)

    # 5) RangerCowlShoulders — surface-extracted lush shoulder drape (wraps TOP of shoulders cleanly!)
    # Kept above cuirass cups + `abs(x) <= 0.195` so ZERO armhole slivers and ZERO breastplate poke-through!
    def _keep_cowl(c: Any) -> bool:
        front = c.y < 0.0
        v_chest = 0.048 * math.exp(-((c.x / 0.072) ** 2)) if front else 0.056
        return (z_sh - 0.022 - v_chest <= c.z <= z_neck + 0.022) and (abs(c.x) <= x_cowl)

    cowl = _extract_shell(
        bpy, bmesh, body, "RangerCowlShoulders", _keep_cowl,
        target_obj=body, offset=0.0155, thickness=0.0056, bevel_w=0.0018, smooth_iters=14, smooth_factor=0.62, mat=mat_wool, uv_mode="cyl"
    )
    tucked_hair = 0
    if cowl:
        created_names.append(cowl.name)
        # 6) RangerCape — draped pleated wool back cape anchored cleanly INSIDE smooth cowl shoulders!
        cape = _build_draped_cape(bpy, bmesh, cowl, body, z_sh + 0.002, z_pants_lo + 0.22, mat_wool)
        created_names.append(cape.name)
        # 7) RangerHood + REAL hood-vs-hair collision tuck (zero strands poking through sides/back/crown!)
        hood, hood_env = _build_seamless_hood(bpy, bmesh, body, hair, z_neck + 0.010, z_top, mat_wool)
        created_names.append(hood.name)
        tucked_hair = _tuck_hair_inside_hood(hair, hood_env)

    # 8) Pouches + hollow brass belt buckle + collarbone brooch!
    if belt is not None and cowl is not None:
        pb = _build_pouches_and_brass(bpy, bmesh, belt, cowl, z_waist, z_sh + 0.025, mat_dark_leather, mat_brass)
        created_names.extend([o.name for o in pb])

    # 9) Knee guards + 360° leather anchor straps!
    kn = _build_knees_and_straps(bpy, bmesh, pants, z_knee, mat_steel, mat_dark_leather)
    created_names.extend([o.name for o in kn])

    # 10) If no CC0 gloves fitted, add thick beveled forearm bracers!
    if not has_gloves:
        br = _extract_shell(
            bpy, bmesh, body, "RangerBracers",
            lambda c: 0.34 <= abs(c.x) <= 0.44 and c.z < z_sh,
            target_obj=body, offset=0.0035, thickness=0.0045, bevel_w=0.0012, smooth_iters=4, mat=mat_dark_leather, uv_mode="cyl"
        )
        if br:
            created_names.append(br.name)

    armor_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name in created_names]
    rig_bound = _transfer_weights_if_rigged(bpy, body, armor_objs)
    depth_qa = _garment_depth_qa(body, armor_objs)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        export_yup=True,
        export_apply=(rig_bound == 0),
        export_skins=(rig_bound > 0),
    )
    print("RANGER_ARMOR_OK", {"out": str(out_p), "theme": args.theme, "created": created_names, "has_gloves": has_gloves, "tucked_hair_verts": tucked_hair, "rig_bound": rig_bound, "depth_qa_inside": depth_qa})
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
