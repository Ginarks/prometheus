"""Native mesh utilities: `[tool] decimate_glb` (LOD) + `[tool] sculpt_glb` (smooth).

decimate_glb: headless-Blender COLLAPSE decimate; optional planar mode uses DISSOLVE
with an angle limit for flat/low-poly meshes; refuses output < 20% of input (LOD guard).
sculpt_glb: Laplacian smoothing with edge-angle-weighted crease protection (port of
humanoit src/extremities/smoothing.js edgeMoments: adjacent-face dihedral angle;
edges sharper than crease_angle are smoothed at 10% strength).

Usage:
  [tool] decimate_glb <in.glb> | <ratio> [| out.glb] [| planar]
  [tool] sculpt_glb <in.glb> | smooth=0.5,iterations=3,crease_angle=0.7 [| out.glb]
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import json
import re
import subprocess
import tempfile

from engine.fs_ops import resolve_cwd_path

_BLENDER_DECIMATE_SCRIPT = r'''
import bpy, sys, json, math
argv = sys.argv[sys.argv.index("--") + 1:]
IN_PATH, RATIO, OUT_PATH, PLANAR, ANGLE = argv[0], float(argv[1]), argv[2], argv[3] == "1", float(argv[4])
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.import_scene.gltf(filepath=IN_PATH)
except Exception as e:
    print("IMPORT_ERR:", e); sys.exit(2)
meshes = [ob for ob in bpy.context.scene.objects if ob.type == "MESH"]
if not meshes:
    print("NO_MESHES"); sys.exit(3)
total_before = 0
results = []
for ob in meshes:
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    except Exception:
        pass
    faces_before = len(ob.data.polygons)
    total_before += faces_before
    mod = ob.modifiers.new(name="GinDecimate", type="DECIMATE")
    if PLANAR:
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = math.radians(max(0.1, ANGLE))
    else:
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.0, min(1.0, RATIO))
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
        faces_after = len(ob.data.polygons)
    except Exception as e:
        ob.modifiers.remove(mod); faces_after = faces_before
        results.append({"object": ob.name, "error": str(e)})
        continue
    results.append({"object": ob.name, "faces_before": faces_before, "faces_after": faces_after})
total_after = sum(r.get("faces_after", r.get("faces_before", 0)) for r in results)
for ob in bpy.context.scene.objects:
    ob.select_set(False)
for ob in meshes:
    ob.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
try:
    bpy.ops.export_scene.gltf(filepath=OUT_PATH, export_format="GLB", use_selection=True)
except Exception as e:
    print("EXPORT_ERR:", e); sys.exit(4)
print(json.dumps({"faces_before": total_before, "faces_after": total_after, "objects": results}))
'''

_BLENDER_SCULPT_SCRIPT = r'''
import bpy, sys, json, math, bmesh
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:]
IN_PATH, STRENGTH, ITERS, CREASE_COS, OUT_PATH = argv[0], float(argv[1]), int(argv[2]), float(argv[3]), argv[4]
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.import_scene.gltf(filepath=IN_PATH)
except Exception as e:
    print("IMPORT_ERR:", e); sys.exit(2)
meshes = [ob for ob in bpy.context.scene.objects if ob.type == "MESH"]
if not meshes:
    print("NO_MESHES"); sys.exit(3)
report = []
cos_t = math.cos(CREASE_COS * math.pi)
for ob in meshes:
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    crease = {}
    for e in bm.edges:
        if len(e.link_faces) == 2:
            dot = max(-1.0, min(1.0, e.link_faces[0].normal.dot(e.link_faces[1].normal)))
            crease[e.index] = math.acos(dot) / math.pi
    n_moves = 0
    for _ in range(ITERS):
        moves = {}
        for v in bm.verts:
            nbrs = []
            vmax = 0.0
            for e in v.link_edges:
                c = crease.get(e.index, 0.0)
                if c > vmax:
                    vmax = c
                nb = e.other_vert(v)
                if nb is not v:
                    nbrs.append(nb)
            if not nbrs:
                continue
            protect = vmax > cos_t
            lap = Vector((0.0, 0.0, 0.0))
            wsum = 0.0
            for nb in nbrs:
                lap += nb.co
                wsum += 1.0
            avg = lap / max(wsum, 1.0)
            scale = STRENGTH * (0.1 if protect else 1.0)
            moves[v.index] = v.co + (avg - v.co) * scale
            n_moves += 1
        for vi, co in moves.items():
            bm.verts[vi].co = co
    bm.to_mesh(me)
    bm.free()
    me.update()
    report.append({"object": ob.name, "verts_smoothed": n_moves})
for ob in bpy.context.scene.objects:
    ob.select_set(False)
for ob in meshes:
    ob.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
try:
    bpy.ops.export_scene.gltf(filepath=OUT_PATH, export_format="GLB", use_selection=True)
except Exception as e:
    print("EXPORT_ERR:", e); sys.exit(4)
print(json.dumps({"objects": report, "strength": STRENGTH, "iterations": ITERS}))
'''


def _find_blender():
    import shutil
    return shutil.which("blender")


def _run_blender_mesh_script(script, args, *, timeout=300, on_progress=None):
    blender_bin = _find_blender()
    if not blender_bin:
        return False, "error: blender not found on PATH"
    if on_progress:
        try:
            on_progress("blender mesh op")
        except Exception:
            pass
    tmp_script = None
    try:
        with tempfile.NamedTemporaryFile("w", prefix="gin_meshop_", suffix=".py", delete=False) as f:
            f.write(script)
            tmp_script = f.name
        proc = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--python", tmp_script, "--", *args],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
            return False, f"error: blender mesh op failed: {err}"
        # Blender prints "Blender quit" AFTER the script, so scan stdout for the JSON payload
        # (last line starting with '{') instead of trusting the final line.
        payload = ""
        for ln in reversed((proc.stdout or "").splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                payload = s
                break
        return True, payload
    except subprocess.TimeoutExpired:
        return False, f"error: blender mesh op timed out after {timeout}s"
    finally:
        if tmp_script:
            try:
                Path(tmp_script).unlink(missing_ok=True)
            except OSError:
                pass


def native_decimate_glb(arg, *, cwd=None, on_progress=None):
    """[tool] decimate_glb <in.glb> | <ratio|preset> [| out.glb] [| planar]"""
    from engine.asset_ops import _notify, _render_mesh_preview
    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if len(segs) < 2:
        return ("error: usage: decimate_glb <in.glb> | <ratio 0-1 or low|mid|high> "
                "[| out.glb] [| planar]")
    in_path = resolve_cwd_path(segs[0], cwd)
    if not in_path.is_file():
        return f"error: input not found: {in_path}"
    ratio_tok = segs[1].lower()
    preset_map = {"low": 0.25, "mid": 0.5, "high": 0.85, "lod": 0.5}
    if ratio_tok in preset_map:
        ratio = preset_map[ratio_tok]
    else:
        try:
            ratio = float(ratio_tok)
        except ValueError:
            return f"error: bad ratio '{segs[1]}' (use 0-1 or low|mid|high)"
        if not (0.0 < ratio <= 1.0):
            return "error: ratio must be in (0, 1]"
    planar = any(s.lower() == "planar" for s in segs[2:])
    out_segs = [s for s in segs[2:] if s.lower() != "planar"]
    if out_segs:
        out_path = resolve_cwd_path(out_segs[0], cwd)
    else:
        out_path = in_path.with_name(in_path.stem + "_lod" + in_path.suffix)
    if out_path.resolve() == in_path.resolve():
        out_path = in_path.with_name(in_path.stem + "_lod.glb")
    _notify(on_progress, "decimate")
    ok, last = _run_blender_mesh_script(
        _BLENDER_DECIMATE_SCRIPT,
        [str(in_path), str(ratio), str(out_path), "1" if planar else "0", "5.0"],
        timeout=300, on_progress=on_progress,
    )
    if not ok:
        return last
    try:
        info = json.loads(last)
    except Exception:
        info = {}
    fb, fa = info.get("faces_before", 0), info.get("faces_after", 0)
    # Guard only fires for accidental over-decimation: if the caller deliberately asked
    # for ratio < 0.2, honor it (LOD chains legitimately go to 0.02).
    if fb and ratio >= 0.2 and fa < 0.2 * fb:
        out_path.unlink(missing_ok=True)
        return f"error: LOD guard — output {fa} faces is <20% of input {fb}; refused, input kept (use an explicit ratio < 0.2 for deep LODs)"
    if fb and fa < 0.2 * fb:
        msg_warn = f" (LOD chain: {fa} faces = {fa/fb*100:.1f}% of input, deep-LOD honored)"
    else:
        msg_warn = ""
    if not out_path.is_file():
        return f"error: decimate produced no output at {out_path}"
    size = out_path.stat().st_size
    msg = f"[3d] decimated {out_path}: {in_path.name} {fb} -> {fa} faces ({ratio:.2f}x){msg_warn}"
    if planar:
        msg += " [planar]"
    msg += f" ({size}B)"
    try:
        _render_mesh_preview(_find_blender(), out_path, out_path.with_suffix(".preview.png"))
    except Exception:
        pass
    return msg


def native_sculpt_glb(arg, *, cwd=None, on_progress=None):
    """[tool] sculpt_glb <in.glb> | smooth=0.5,iterations=3,crease_angle=0.7 [| out.glb]"""
    from engine.asset_ops import _notify, _render_mesh_preview
    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if len(segs) < 2:
        return ("error: usage: sculpt_glb <in.glb> | smooth=0.5,iterations=3,crease_angle=0.7 "
                "[| out.glb]")
    in_path = resolve_cwd_path(segs[0], cwd)
    if not in_path.is_file():
        return f"error: input not found: {in_path}"
    opts = {}
    for kv in re.split(r"[,;\s]+", segs[1]):
        if "=" in kv:
            k, _, v = kv.partition("=")
            opts[k.strip().lower()] = v.strip()
    rest = [s for s in segs[2:]]
    out_toks = [s for s in rest if "=" not in s]
    try:
        strength = float(opts.get("smooth", opts.get("strength", "0.5")))
    except ValueError:
        return "error: smooth= must be a number (0-1 typical)"
    try:
        iters = int(float(opts.get("iterations", opts.get("iters", "3"))))
    except ValueError:
        return "error: iterations= must be an integer"
    try:
        crease = float(opts.get("crease_angle", opts.get("crease", "0.7")))
    except ValueError:
        return "error: crease_angle= must be a number (0-1)"
    strength = max(0.0, min(1.0, strength))
    iters = max(1, min(50, iters))
    crease = max(0.0, min(1.0, crease))
    if out_toks:
        out_path = resolve_cwd_path(out_toks[0], cwd)
    else:
        out_path = in_path.with_name(in_path.stem + "_smooth" + in_path.suffix)
    if out_path.resolve() == in_path.resolve():
        out_path = in_path.with_name(in_path.stem + "_smooth.glb")
    _notify(on_progress, "sculpt")
    ok, last = _run_blender_mesh_script(
        _BLENDER_SCULPT_SCRIPT,
        [str(in_path), str(strength), str(iters), str(crease), str(out_path)],
        timeout=300, on_progress=on_progress,
    )
    if not ok:
        return last
    try:
        info = json.loads(last)
    except Exception:
        info = {}
    if not out_path.is_file():
        return f"error: sculpt produced no output at {out_path}"
    size = out_path.stat().st_size
    n_obj = len(info.get("objects", []))
    msg = (f"[3d] smoothed {out_path} ({n_obj} mesh object(s): strength={strength}, "
           f"iterations={iters}, crease_angle={crease}) ({size}B)")
    try:
        _render_mesh_preview(_find_blender(), out_path, out_path.with_suffix(".preview.png"))
    except Exception:
        pass
    return msg