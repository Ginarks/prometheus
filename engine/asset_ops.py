"""VRAM-yielding 2D image and 3D mesh/Blender asset generation (`[tool] gen_img`, `[tool] gen_3d`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from core.config import get_env_first
from engine.fs_ops import resolve_cwd_path
from engine.router import resolve_tier_name


def _notify(on_progress: Callable[[str], None] | None, stage: str) -> None:
    if on_progress is None:
        return
    try:
        on_progress(stage)
    except Exception:
        pass


@contextmanager
def yield_server_vram(
    server_manager: Any,
    state: Any,
    *,
    enabled: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> Iterator[bool]:
    """Stop managed llama-server during heavy GPU asset generation and reload prior tier afterward."""
    if not enabled or server_manager is None or state is None:
        yield False
        return
    prev_model = str(getattr(state, "active_server_model", "") or "").strip()
    prev_pid = getattr(state, "active_server_pid", None)
    has_proc = getattr(server_manager, "_proc", None) is not None
    prev_tier = resolve_tier_name(prev_model) if prev_model else ""
    tier_cmds = getattr(server_manager, "tier_cmds", {}) or {}
    has_managed_cmd = bool(
        prev_tier
        and (
            tier_cmds.get(prev_tier) is not None
            or get_env_first(
                f"GIN_LLM_CMD_{prev_tier.upper()}",
                f"GIN_LLAMA_CMD_{prev_tier.upper()}",
                "GIN_LLM_CMD",
                "GIN_LLAMA_CMD",
            )
        )
    )
    should_yield = bool(has_proc or (prev_pid is not None and has_managed_cmd))
    if not should_yield:
        yield False
        return

    _notify(on_progress, "yielding VRAM")
    server_manager.stop(state)
    try:
        yield True
    finally:
        if prev_tier and has_managed_cmd:
            _notify(on_progress, "restoring LLM")
            try:
                server_manager.ensure_tier(state, prev_tier)
            except Exception:
                pass


def _parse_asset_spec(
    arg: str,
    *,
    default_ext: str,
    default_prefix: str,
    cwd: str | None,
) -> tuple[str, Path, dict[str, Any]]:
    """Parse '<prompt> | <out_path> [| WxH]' or quoted/plain prompt into (prompt, abs_out_path, opts)."""
    raw = (arg or "").strip()
    opts: dict[str, Any] = {
        "width": 1024,
        "height": 1024,
        "image": "",
        "preview": "",
        "engine": "",
        "anim": "",
        "mode": "",
        "hq": False,
        "critique": False,
    }
    if not raw:
        return "", resolve_cwd_path(f"assets/{default_prefix}{default_ext}", cwd), opts

    if "|" in raw:
        segs = [s.strip() for s in raw.split("|") if s.strip()]
        prompt = segs[0] if segs else ""
        out_raw = ""
        for extra in segs[1:]:
            dim_m = re.match(r"^(\d{2,4})x(\d{2,4})$", extra, re.IGNORECASE)
            low_extra = extra.lower()
            if dim_m:
                opts["width"] = max(64, min(2048, int(dim_m.group(1))))
                opts["height"] = max(64, min(2048, int(dim_m.group(2))))
            elif low_extra.startswith("img:") or low_extra.startswith("image:"):
                opts["image"] = extra.split(":", 1)[1].strip()
            elif low_extra.startswith("preview:"):
                opts["preview"] = extra.split(":", 1)[1].strip()
            elif low_extra.startswith("engine:"):
                opts["engine"] = extra.split(":", 1)[1].strip().lower()
            elif low_extra.startswith("anim:") or low_extra.startswith("animate:"):
                opts["anim"] = extra.split(":", 1)[1].strip().lower()
            elif low_extra in ("hq", "detail", "high"):
                opts["hq"] = True
            elif low_extra in ("tile", "seamless", "texture"):
                opts["mode"] = "tile"
            elif low_extra in ("skybox", "panorama", "hdri", "env"):
                opts["mode"] = "skybox"
            elif low_extra in ("sprite", "cutout", "icon"):
                opts["mode"] = "sprite"
            elif low_extra in ("refine", "critique", "inspect"):
                opts["critique"] = True
            elif not out_raw:
                out_raw = extra
    else:
        prompt = raw
        out_raw = ""
        try:
            toks = shlex.split(raw)
        except ValueError:
            toks = raw.split()
        if len(toks) >= 2 and Path(toks[-1]).suffix.lower() in (
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".glb",
            ".gltf",
            ".stl",
            ".obj",
        ):
            out_raw = toks[-1]
            prompt = " ".join(toks[:-1]).strip()

    if not out_raw:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_raw = f"assets/{default_prefix}_{ts}{default_ext}"
    out_path = resolve_cwd_path(out_raw, cwd)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return prompt, out_path, opts


def _render_cmd_argv(
    template: str,
    *,
    prompt: str,
    out_path: Path,
    width: int = 1024,
    height: int = 1024,
    image: str = "",
) -> list[str]:
    tokens = shlex.split(template)
    subs = {
        "{prompt}": prompt,
        "{out}": str(out_path),
        "{width}": str(width),
        "{height}": str(height),
        "{image}": image,
    }
    argv: list[str] = []
    for tok in tokens:
        expanded = tok
        for key, val in subs.items():
            if key in expanded:
                expanded = expanded.replace(key, val)
        if expanded in ("~",) or expanded.startswith("~/"):
            expanded = os.path.expanduser(expanded)
        argv.append(expanded)
    return argv


def _comfy_generate_image(
    base_url: str,
    *,
    prompt: str,
    out_path: Path,
    width: int,
    height: int,
    timeout: float = 120.0,
) -> tuple[bool, str]:
    clean = base_url.strip().rstrip("/")
    ckpt = (os.environ.get("GIN_COMFY_CKPT") or "").strip()
    if not ckpt:
        try:
            with urllib.request.urlopen(f"{clean}/object_info/CheckpointLoaderSimple", timeout=5) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="replace"))
            ckpts = (
                info.get("CheckpointLoaderSimple", {})
                .get("input", {})
                .get("required", {})
                .get("ckpt_name", [[]])[0]
            )
            if ckpts:
                ckpt = str(ckpts[0])
        except Exception:
            ckpt = ""
    if not ckpt:
        return False, "no ComfyUI checkpoint found (set GIN_COMFY_CKPT or load a model in ComfyUI)"

    graph = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": random.randint(1, 2**31 - 1),
                "steps": int(os.environ.get("GIN_COMFY_STEPS", "20") or 20),
                "cfg": float(os.environ.get("GIN_COMFY_CFG", "7.0") or 7.0),
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, watermark, low quality", "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "gintools", "images": ["8", 0]}},
    }
    payload = json.dumps({"prompt": graph}).encode("utf-8")
    req = urllib.request.Request(
        f"{clean}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            prompt_id = json.loads(resp.read().decode("utf-8", errors="replace")).get("prompt_id")
    except Exception as exc:
        return False, f"ComfyUI /prompt error: {exc}"
    if not prompt_id:
        return False, "ComfyUI did not return prompt_id"

    deadline = time.monotonic() + max(10.0, float(timeout))
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{clean}/history/{prompt_id}", timeout=5) as resp:
                hist = json.loads(resp.read().decode("utf-8", errors="replace"))
            entry = hist.get(prompt_id)
            if isinstance(entry, dict) and entry.get("outputs"):
                for out_node in entry["outputs"].values():
                    images = out_node.get("images") or []
                    if images:
                        meta = images[0]
                        qs = urllib.parse.urlencode(
                            {
                                "filename": meta.get("filename", ""),
                                "subfolder": meta.get("subfolder", ""),
                                "type": meta.get("type", "output"),
                            }
                        )
                        with urllib.request.urlopen(f"{clean}/view?{qs}", timeout=15) as img_resp:
                            out_path.write_bytes(img_resp.read())
                        return True, f"ComfyUI ({ckpt})"
        except Exception:
            pass
        time.sleep(0.5)
    return False, f"ComfyUI timed out after {timeout:.0f}s"


def _run_2d_generation(
    *,
    prompt: str,
    out_path: Path,
    width: int,
    height: int,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> tuple[bool, str]:
    """Run configured 2D generator (local sd-cli / ComfyUI, or VPN-guarded remote images API)."""
    from engine.remote import normalize_online_mode, normalize_require_vpn, remote_generate_image

    eff_online = normalize_online_mode(
        online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
    )
    eff_vpn = normalize_require_vpn(
        require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
    )
    cmd_tpl = (os.environ.get("GIN_IMG_CMD") or os.environ.get("GIN_SD_CMD") or "").strip()
    comfy_url = (os.environ.get("GIN_COMFY_URL") or "").strip()

    # online: remote only (never fall back to local). hybrid: try the
    # VPN-guarded remote first, fall back to local generation only on failure.
    # offline: never touch the network.
    if eff_online in ("online", "hybrid"):
        ok_r, msg_r = remote_generate_image(
            prompt=prompt,
            out_path=out_path,
            width=width,
            height=height,
            require_vpn=eff_vpn,
        )
        if ok_r or eff_online == "online" or (not cmd_tpl and not comfy_url):
            return ok_r, msg_r

    if not cmd_tpl and not comfy_url:
        return (
            False,
            "no 2D image backend configured; set GIN_IMG_CMD / GIN_SD_CMD, "
            "GIN_COMFY_URL in .env, or switch to `/online hybrid` with NanoGPT key",
        )
    if cmd_tpl:
        argv = _render_cmd_argv(
            cmd_tpl,
            prompt=prompt,
            out_path=out_path,
            width=width,
            height=height,
        )
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return False, "gen_img timed out after 180s"
        except OSError as exc:
            return False, f"failed running GIN_IMG_CMD: {exc}"
        if proc.returncode != 0 or not out_path.is_file():
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
            return False, f"gen_img failed: {err}"
        return True, str(out_path)

    ok, msg = _comfy_generate_image(
        comfy_url,
        prompt=prompt,
        out_path=out_path,
        width=width,
        height=height,
    )
    if not ok:
        if eff_online == "hybrid":
            return remote_generate_image(
                prompt=prompt,
                out_path=out_path,
                width=width,
                height=height,
                require_vpn=eff_vpn,
            )
        return False, msg
    return True, f"via {msg}"


def _format_2d_prompt(prompt: str, mode: str) -> str:
    """Apply optional conditioning for seamless textures (`tile`), `skybox` panoramas, or `sprite` cutouts."""
    clean = (prompt or "").strip()
    low = clean.lower()
    if mode == "tile":
        if any(k in low for k in ("tileable", "seamless")):
            return clean
        return (
            f"{clean}, seamless tileable repeating texture, orthographic flat top-down surface, "
            "edge-to-edge repeating pattern, even diffuse lighting, no border, no vignette, no text"
        )
    if mode == "skybox":
        if any(k in low for k in ("equirectangular", "panorama", "skybox")):
            return clean
        return (
            f"{clean}, 360 degree equirectangular panorama environment map, continuous seamless horizon, "
            "wide atmospheric vista, no text, no watermark"
        )
    if mode == "sprite":
        if any(k in low for k in ("white background", "plain background", "isolated")):
            return clean
        return (
            f"{clean}, crisp centered isolated 2D asset on plain solid white background, "
            "clean silhouette, even lighting, no text"
        )
    return clean


def native_gen_img(
    arg: str,
    *,
    cwd: str | None = None,
    server_manager: Any = None,
    state: Any = None,
    on_progress: Callable[[str], None] | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str:
    """Generate a 2D image via GIN_IMG_CMD/GIN_COMFY_URL or VPN-guarded remote /images/generations."""
    from engine.remote import normalize_online_mode

    prompt, out_path, opts = _parse_asset_spec(arg, default_ext=".png", default_prefix="img", cwd=cwd)
    if not prompt:
        return "error: usage: gen_img <prompt> | <out.png> [| WxH] [| tile|skybox|sprite]"

    eff_online = normalize_online_mode(
        online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
    )
    has_local = bool((os.environ.get("GIN_IMG_CMD") or os.environ.get("GIN_SD_CMD") or os.environ.get("GIN_COMFY_URL") or "").strip())
    if not has_local and eff_online == "offline":
        return (
            "error: no 2D image backend configured; set GIN_IMG_CMD / GIN_SD_CMD, "
            "GIN_COMFY_URL in .env, or enable `/online hybrid` with NanoGPT key"
        )

    eff_prompt = _format_2d_prompt(prompt, str(opts.get("mode") or ""))
    yield_flag = (
        eff_online != "online"
        and has_local
        and os.environ.get("GIN_ASSET_YIELD_VRAM", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    with yield_server_vram(server_manager, state, enabled=yield_flag, on_progress=on_progress) as yielded:
        vram_note = " (yielded & restored LLM VRAM)" if yielded else ""
        _notify(on_progress, "generating")
        ok, detail = _run_2d_generation(
            prompt=eff_prompt,
            out_path=out_path,
            width=opts["width"],
            height=opts["height"],
            online_mode=online_mode,
            require_vpn=require_vpn,
        )
        if not ok:
            return f"error: {detail}{vram_note}"
        via = f" {detail}" if detail.startswith("via ") else ""
        return f"[img] generated {out_path}{via} ({out_path.stat().st_size}B){vram_note} — inspect with [tool] see {out_path}"


_BLENDER_PROCEDURAL_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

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


_BLENDER_ANIM_GLB_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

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


def _apply_glb_animation(
    blender_bin: str | None,
    in_path: Path,
    out_path: Path,
    preset: str = "bob",
) -> tuple[bool, str]:
    """Attach a keyframed GLTF animation Action clip onto `in_path` via headless Blender."""
    if not blender_bin or not in_path.is_file():
        return False, "blender binary or input .glb missing"
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_anim_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_ANIM_GLB_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--python", str(tmp_script), "--", str(in_path), str(out_path), preset],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode == 0 and out_path.is_file():
            if ":" in preset or "," in preset:
                return True, preset
            return True, f"Anim_{preset}"
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-240:]
        return False, err
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)


def native_anim_glb(arg: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Attach keyframed GLTF Actions (`bob|spin|hover|sway|recoil|bounce` or `node:preset,...`) onto a .glb."""
    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if not segs:
        return "error: usage: anim_glb <in.glb> | <bob|spin|hover|sway|recoil|bounce|node:preset> [| out.glb]"
    in_path = resolve_cwd_path(segs[0], cwd)
    if not in_path.is_file():
        return f"error: input mesh not found: {in_path}"
    preset = (segs[1].lower() if len(segs) >= 2 else "bob")
    if preset.startswith("anim:"):
        preset = preset.split(":", 1)[1].strip() or "bob"
    out_path = resolve_cwd_path(segs[2], cwd) if len(segs) >= 3 else in_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")
    _notify(on_progress, f"anim:{preset}")
    ok, info = _apply_glb_animation(blender_bin, in_path, out_path, preset=preset)
    if not ok:
        return f"error: anim_glb failed: {info}"
    return f"[anim] embedded '{info}' in {out_path} ({out_path.stat().st_size}B — play via THREE.AnimationMixer)"


_BLENDER_PREVIEW_SCRIPT = r"""
import sys
from pathlib import Path
import bpy
from mathutils import Vector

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
radius = max(0.5, ext.length * 0.5)
# Frame by maximum axis extent so tall humanoids/structures never clip top/bottom tile edges.
frame_r = max(radius, max(ext.x, ext.y, ext.z) * 0.72)

add_light("Key", "AREA", center + Vector((frame_r * 3.0, -frame_r * 2.5, frame_r * 3.5)), 450.0 * max(1.0, radius * radius))
add_light("Fill", "AREA", center + Vector((-frame_r * 3.0, -frame_r * 1.5, frame_r * 2.0)), 150.0 * max(1.0, radius * radius))
add_light("Rim", "POINT", center + Vector((0.0, frame_r * 3.5, frame_r * 2.8)), 220.0 * max(1.0, radius * radius))

cam_data = bpy.data.cameras.new("Cam")
cam_ob = bpy.data.objects.new("Cam", cam_data)
col.objects.link(cam_ob)
cam_ob.location = center + Vector((frame_r * 2.25, -frame_r * 2.25, frame_r * 1.4))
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

try:
    import os
    import tempfile
    import numpy as np

    angles = (
        ("front3q", center + Vector((frame_r * 2.25, -frame_r * 2.25, frame_r * 1.4))),
        ("right", center + Vector((frame_r * 2.75, frame_r * 0.2, frame_r * 0.75))),
        ("back", center + Vector((-frame_r * 2.25, frame_r * 2.25, frame_r * 1.3))),
        ("top", center + Vector((frame_r * 0.4, -frame_r * 1.2, frame_r * 3.0))),
    )
    scene.render.resolution_x = 256
    scene.render.resolution_y = 256
    grid = np.zeros((512, 512, 4), dtype=np.float32)
    offsets = ((256, 0), (256, 256), (0, 0), (0, 256))
    with tempfile.TemporaryDirectory(prefix="gin_turn_") as tdir:
        for (tag, pos), (row_off, col_off) in zip(angles, offsets):
            tile_p = Path(tdir) / f"{tag}.png"
            cam_ob.location = pos
            cam_ob.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(tile_p)
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(str(tile_p))
            px = np.asarray(im.pixels, dtype=np.float32).reshape(256, 256, 4)
            grid[row_off : row_off + 256, col_off : col_off + 256] = px
            bpy.data.images.remove(im)

    sheet = bpy.data.images.new("Turnaround", width=512, height=512, alpha=True)
    sheet.pixels.foreach_set(grid.ravel())
    sheet.filepath_raw = str(out_preview)
    sheet.file_format = "PNG"
    sheet.save()
except Exception:
    cam_ob.location = center + Vector((frame_r * 2.25, -frame_r * 2.25, frame_r * 1.4))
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
from mathutils import Vector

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


def _apply_glb_animation(
    blender_bin: str | None,
    in_path: Path,
    out_path: Path,
    preset: str = "bob",
) -> tuple[bool, str]:
    """Attach a keyframed GLTF animation Action clip onto `in_path` via headless Blender."""
    if not blender_bin or not in_path.is_file():
        return False, "blender binary or input .glb missing"
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_anim_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_ANIM_GLB_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--python", str(tmp_script), "--", str(in_path), str(out_path), preset],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode == 0 and out_path.is_file():
            if ":" in preset or "," in preset:
                return True, preset
            return True, f"Anim_{preset}"
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-240:]
        return False, err
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)


def native_anim_glb(arg: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Attach keyframed GLTF Actions (`bob|spin|hover|sway|recoil|bounce` or `node:preset,...`) onto a .glb."""
    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if not segs:
        return "error: usage: anim_glb <in.glb> | <bob|spin|hover|sway|recoil|bounce|node:preset> [| out.glb]"
    in_path = resolve_cwd_path(segs[0], cwd)
    if not in_path.is_file():
        return f"error: input mesh not found: {in_path}"
    preset = (segs[1].lower() if len(segs) >= 2 else "bob")
    if preset.startswith("anim:"):
        preset = preset.split(":", 1)[1].strip() or "bob"
    out_path = resolve_cwd_path(segs[2], cwd) if len(segs) >= 3 else in_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")
    _notify(on_progress, f"anim:{preset}")
    ok, info = _apply_glb_animation(blender_bin, in_path, out_path, preset=preset)
    if not ok:
        return f"error: anim_glb failed: {info}"
    return f"[anim] embedded '{info}' in {out_path} ({out_path.stat().st_size}B — play via THREE.AnimationMixer)"


def _render_mesh_preview(blender_bin: str | None, mesh_path: Path, preview_path: Path) -> bool:
    if not blender_bin or not mesh_path.is_file():
        return False
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_prev_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_PREVIEW_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--python", str(tmp_script), "--", str(mesh_path), str(preview_path)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        return proc.returncode == 0 and preview_path.is_file()
    except Exception:
        return False
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)


def _format_concept_prompt(prompt: str) -> str:
    """Condition 3D concept image prompts for clean isolation while respecting any user art style."""
    clean = (prompt or "").strip()
    low = clean.lower()
    if any(k in low for k in ("white background", "plain background", "isolated object", "studio lighting")):
        return clean
    style_cues = (
        "low poly",
        "low-poly",
        "ps1",
        "retro",
        "pixel",
        "voxel",
        "cel",
        "toon",
        "anime",
        "painterly",
        "watercolor",
        "pastel",
        "clay",
        "sketch",
        "stylized",
        "minimal",
        "cartoon",
        "hand-painted",
    )
    if any(cue in low for cue in style_cues):
        return (
            f"{clean}, single isolated 3D object matching the requested art style, clean silhouette, "
            "centered three-quarter view, plain solid white background, soft even studio lighting, no text"
        )
    return (
        f"{clean}, single isolated game-ready 3D asset, clean silhouette, crisp PBR surface detail "
        "with distinct materials, centered three-quarter view, plain solid white background, soft even studio lighting, no text"
    )


def native_gen_3d(
    arg: str,
    *,
    cwd: str | None = None,
    server_manager: Any = None,
    state: Any = None,
    on_progress: Callable[[str], None] | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str:
    """Generate a 3D mesh (.glb/.stl/.obj) + preview PNG via Text/Image -> Hunyuan3D (GIN_3D_CMD) or Blender."""
    prompt, out_path, opts = _parse_asset_spec(arg, default_ext=".glb", default_prefix="model", cwd=cwd)
    if not prompt:
        return "error: usage: gen_3d <prompt_or_script> | <out.glb|stl|obj> [| img:ref.png] [| preview:out.png]"

    preview_path = (
        resolve_cwd_path(opts["preview"], cwd)
        if opts["preview"]
        else out_path.with_suffix(".preview.png")
    )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_tpl = (os.environ.get("GIN_3D_CMD") or "").strip()
    blender_bin = shutil.which("blender")

    low_prompt = prompt.lower()
    custom_script: Path | None = None
    blender_prompt = prompt
    wants_blender = False
    if low_prompt.startswith("script:"):
        custom_script = resolve_cwd_path(prompt.split(":", 1)[1].strip(), cwd)
        wants_blender = True
    elif low_prompt.startswith(("blender:", "procedural:")):
        blender_prompt = prompt.split(":", 1)[1].strip() or "monolith"
        wants_blender = True
    elif prompt.endswith(".py") and resolve_cwd_path(prompt, cwd).is_file():
        custom_script = resolve_cwd_path(prompt, cwd)
        wants_blender = True
    elif opts.get("engine") in ("blender", "procedural"):
        wants_blender = True

    use_ai_3d = bool(cmd_tpl) and not wants_blender
    if not use_ai_3d and not blender_bin:
        return "error: no 3D generator available (install blender or set GIN_3D_CMD in .env)"

    yield_flag = os.environ.get("GIN_ASSET_YIELD_VRAM", "1").strip().lower() not in ("0", "false", "no", "off")
    need_vram_yield = use_ai_3d and yield_flag

    with yield_server_vram(server_manager, state, enabled=need_vram_yield, on_progress=on_progress) as yielded:
        vram_note = " (yielded & restored LLM VRAM)" if yielded else ""
        if use_ai_3d:
            ref_img_str = opts["image"]
            concept_note = ""
            if ref_img_str:
                ref_path = resolve_cwd_path(ref_img_str, cwd)
                if not ref_path.is_file():
                    return f"error: reference image not found: {ref_path}{vram_note}"
                ref_img_str = str(ref_path)
            elif "{image}" in cmd_tpl:
                concept_path = out_path.with_suffix(".concept.png")
                img_size = min(1024, max(512, int(opts.get("width") or 512)))
                _notify(on_progress, "concept")
                ok_img, msg_img = _run_2d_generation(
                    prompt=_format_concept_prompt(prompt),
                    out_path=concept_path,
                    width=img_size,
                    height=img_size,
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                )
                if not ok_img or not concept_path.is_file():
                    return f"error: auto concept image for Text->3D failed ({msg_img}); pass | img:<ref.png> or use blender:<prompt>{vram_note}"
                ref_img_str = str(concept_path)
                concept_note = f" | concept={concept_path}"
                _notify(on_progress, "concept ready")

            _notify(on_progress, "mesh+paint")
            argv = _render_cmd_argv(cmd_tpl, prompt=prompt, out_path=out_path, image=ref_img_str)
            if opts.get("hq") and any("hunyuan3d_cli" in tok for tok in argv):
                if "--steps" not in argv:
                    argv.extend(["--steps", "36"])
                if "--res" not in argv:
                    argv.extend(["--res", "512"])
                if "--faces" not in argv:
                    argv.extend(["--faces", "50000"])
            timeout_s = 900 if opts.get("hq") else 600
            try:
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return f"error: gen_3d timed out after {timeout_s}s{vram_note}"
            except OSError as exc:
                return f"error: failed running GIN_3D_CMD: {exc}{vram_note}"
            if proc.returncode != 0 or not out_path.is_file():
                err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
                return f"error: gen_3d failed: {err}{vram_note}"

            if not preview_path.is_file():
                _notify(on_progress, "preview")
                _render_mesh_preview(blender_bin, out_path, preview_path)
            prev_txt = (
                f" | preview={preview_path} (inspect with [tool] see {preview_path})"
                if preview_path.is_file()
                else ""
            )
            ai_summary = f"[3d] generated {out_path} ({out_path.stat().st_size}B){concept_note}{prev_txt}{vram_note}"
            if opts.get("anim") and out_path.suffix.lower() in (".glb", ".gltf"):
                _notify(on_progress, f"anim:{opts['anim']}")
                a_ok, a_info = _apply_glb_animation(blender_bin, out_path, out_path, preset=opts["anim"])
                if a_ok:
                    ai_summary += f" | anim={a_info}"
        else:
            ai_summary = ""

    if use_ai_3d:
        want_critique = bool(opts.get("critique")) or os.environ.get("GIN_3D_CRITIQUE", "").strip() == "1"
        if want_critique and preview_path.is_file() and server_manager is not None and server_manager.check_health():
            _notify(on_progress, "critique")
            try:
                from engine.media_ops import native_see

                crit_res = native_see(
                    f"{preview_path} | In 2 concise bullets, grade geometry silhouette & texture fidelity for '{prompt}' and note any defect.",
                    cwd=cwd,
                    base_url=server_manager.base_url,
                )
                if crit_res and not crit_res.lower().startswith("error:"):
                    ai_summary += f"\n  [3d-critique] {crit_res.strip()[:500]}"
            except Exception:
                pass
        return ai_summary

    tmp_script: Path | None = None
    try:
        if custom_script is not None:
            if not custom_script.is_file():
                return f"error: Blender script not found: {custom_script}"
            script_path = custom_script
            extra_args = [str(out_path), str(preview_path)]
        else:
            with tempfile.NamedTemporaryFile(
                prefix="gin_bpy_",
                suffix=".py",
                mode="w",
                encoding="utf-8",
                delete=False,
            ) as tf:
                tf.write(_BLENDER_PROCEDURAL_SCRIPT)
                tmp_script = Path(tf.name)
            script_path = tmp_script
            extra_args = [blender_prompt, str(out_path), str(preview_path)]

        _notify(on_progress, "blender")
        argv = [blender_bin, "-b", "--factory-startup", "--python", str(script_path), "--", *extra_args]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "error: headless Blender timed out after 120s"
    except OSError as exc:
        return f"error: headless Blender failed: {exc}"
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
        return f"error: headless Blender export failed: {err}"
    prev_txt = (
        f" | preview={preview_path} (inspect with [tool] see {preview_path})"
        if preview_path.is_file()
        else ""
    )
    anim_note = ""
    if opts.get("anim") and out_path.suffix.lower() in (".glb", ".gltf"):
        _notify(on_progress, f"anim:{opts['anim']}")
        a_ok, a_info = _apply_glb_animation(blender_bin, out_path, out_path, preset=opts["anim"])
        if a_ok:
            anim_note = f" | anim={a_info}"
    return f"[3d] generated {out_path} ({out_path.stat().st_size}B){prev_txt}{anim_note}"


def native_preview(arg: str = "", *, cwd: str | None = None) -> str:
    """Resolve an image/3D preview target so the UI displays it inline for the user."""
    from core.state import BASE_DIR
    from ui.img_preview import resolve_preview_target

    cleaned = (arg or "").strip()
    target = resolve_preview_target(cleaned, cwd=cwd, base_dir=BASE_DIR)
    if target is None:
        return f"error: preview target not found: {cleaned or '(no recent image)'}"
    return f"[preview] shown {target} ({target.stat().st_size}B — rendered inline to user)"


def native_snap(arg: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Capture a headless Chromium/WebGL PNG screenshot of a live URL or local HTML file."""
    target_raw, out_path, opts = _parse_asset_spec(arg, default_ext=".png", default_prefix="snap", cwd=cwd)
    if not target_raw:
        return "error: usage: snap <url_or_html> [| out.png] [| WxH]"
    browser_bin = next(
        (shutil.which(name) for name in ("chromium", "google-chrome", "chromium-browser", "brave-browser") if shutil.which(name)),
        None,
    )
    if not browser_bin:
        return "error: no headless Chromium/Chrome binary found on PATH"

    target_url = target_raw
    if not re.match(r"^(?:https?|file|data):", target_raw, flags=re.IGNORECASE):
        local_path = resolve_cwd_path(target_raw, cwd)
        if not local_path.exists():
            return f"error: file or URL not found: {target_raw}"
        target_url = local_path.resolve().as_uri()

    w, h = 1280, 720
    if re.search(r"\|\s*\d{2,4}x\d{2,4}\b", arg or "", flags=re.IGNORECASE):
        w = max(320, min(2560, int(opts.get("width", 1280))))
        h = max(240, min(1440, int(opts.get("height", 720))))
    budget_ms = 3200
    for tok in (p.strip() for p in (arg or "").split("|")[1:]):
        if tok.lower().startswith("wait:"):
            try:
                budget_ms = max(500, min(15000, int(tok.split(":", 1)[1].strip())))
            except ValueError:
                pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _notify(on_progress, "snap")
    base_argv = [
        browser_bin,
        "--headless",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--enable-unsafe-swiftshader",
        "--run-all-compositor-stages-before-draw",
        f"--window-size={w},{h}",
        f"--virtual-time-budget={budget_ms}",
        f"--screenshot={out_path}",
    ]
    try:
        proc = subprocess.run([*base_argv, target_url], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "error: headless Chromium screenshot timed out after 30s"
    except OSError as exc:
        return f"error: failed to launch Chromium ({exc})"

    if proc.returncode != 0 or not out_path.is_file():
        profile_dir = tempfile.mkdtemp(prefix="gin_chr_")
        try:
            retry_argv = [
                *base_argv[:-1],
                "--no-sandbox",
                "--disable-dev-shm-usage",
                f"--user-data-dir={profile_dir}",
                base_argv[-1],
                target_url,
            ]
            proc = subprocess.run(retry_argv, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "error: headless Chromium screenshot timed out after 30s"
        except OSError as exc:
            return f"error: failed to launch Chromium ({exc})"
        finally:
            shutil.rmtree(profile_dir, ignore_errors=True)

    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
        return f"error: headless screenshot failed: {err}"
    snap_bytes = out_path.stat().st_size
    if snap_bytes < 10_000:
        return (
            f"[snap] captured {out_path} ({snap_bytes}B) from {target_url} "
            f"(warning: PNG is only {snap_bytes}B — likely blank/covered canvas; "
            f"inspect with [tool] see {out_path} and check mount container ID, CSS overlay, port conflict, or console errors)"
        )
    return f"[snap] captured {out_path} ({snap_bytes}B) from {target_url} (inspect with [tool] see {out_path})"


def dispatch_native_asset(
    text: str,
    *,
    cwd: str | None = None,
    server_manager: Any = None,
    state: Any = None,
    on_progress: Callable[[str], None] | None = None,
) -> str | None:
    """Execute [tool] gen_img / [tool] gen_3d / [tool] snap / [tool] preview commands; return None for other verbs."""
    stripped = (text or "").strip()
    low = stripped.lower()
    if low == "[tool] preview":
        return native_preview("", cwd=cwd)
    if low.startswith("[tool] preview "):
        return native_preview(stripped[15:].strip(), cwd=cwd)
    if low == "[tool] snap":
        return "error: usage: snap <url_or_html> [| out.png] [| WxH]"
    if low.startswith("[tool] snap "):
        return native_snap(stripped[12:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] anim_glb":
        return "error: usage: anim_glb <in.glb> | <bob|spin|hover|sway|recoil|bounce> [| out.glb]"
    if low.startswith("[tool] anim_glb "):
        return native_anim_glb(stripped[16:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] gen_img":
        return "error: usage: gen_img <prompt> | <out.png> [| WxH]"
    if low.startswith("[tool] gen_img "):
        return native_gen_img(
            stripped[15:].strip(),
            cwd=cwd,
            server_manager=server_manager,
            state=state,
            on_progress=on_progress,
        )
    if low == "[tool] gen_3d":
        return "error: usage: gen_3d <prompt_or_script> | <out.glb|stl|obj>"
    if low.startswith("[tool] gen_3d "):
        return native_gen_3d(
            stripped[14:].strip(),
            cwd=cwd,
            server_manager=server_manager,
            state=state,
            on_progress=on_progress,
        )
    return None
