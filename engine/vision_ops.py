"""Adaptive visual inspection helpers for `see` (`fast`, `auto`, `detailed`, `ocr`, `ui`, `3d`, `diff`, `meta`).

Handles:
  - Flexible argument parsing (`<path> | <mode> | zoom:<zone> | compare:<other> | <question>`
    as well as legacy `<path> <question>`, quoted paths, and `@path` refs).
  - Direct `.glb`/`.gltf`/`.obj`/`.stl` rendering via headless Blender (4-angle turnaround
    or targeted closeup cameras: `face`, `head`, `hands`, `hand_l`, `hand_r`, `feet`, `front`, `back`, `left`, `right`, `top`).
  - Lossless/high-res 2D region cropping (`crop:top|bottom|left|right|center|face|hands|x0,y0,x1,y1`).
  - Side-by-side labeled image compositing for `diff` / `compare:<path2>` across any VLM.
  - Instant 0-VLM image metadata & blank/solid-canvas detection (`meta` mode + automatic pre-check).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

try:
    from PIL import Image as _PilImage, ImageDraw as _PilDraw
except ImportError:
    _PilImage = None  # type: ignore[assignment]
    _PilDraw = None  # type: ignore[assignment]

MESH_EXTS = frozenset({".glb", ".gltf", ".obj", ".stl"})
VALID_SEE_MODES = ("fast", "auto", "detailed", "ocr", "ui", "3d", "diff", "meta")

_MODE_ALIASES = {
    "fast": "fast",
    "quick": "fast",
    "brief": "fast",
    "low": "fast",
    "auto": "auto",
    "normal": "auto",
    "default": "auto",
    "detailed": "detailed",
    "detail": "detailed",
    "deep": "detailed",
    "high": "detailed",
    "hd": "detailed",
    "critique": "detailed",
    "ocr": "ocr",
    "text": "ocr",
    "read": "ocr",
    "ui": "ui",
    "web": "ui",
    "layout": "ui",
    "3d": "3d",
    "mesh": "3d",
    "model": "3d",
    "diff": "diff",
    "compare": "diff",
    "meta": "meta",
    "info": "meta",
    "stats": "meta",
}


@dataclass(frozen=True)
class SeeModeConfig:
    """Resolution, encoding, token budget, and prompt profile for one `see` mode."""

    name: str
    max_side: int
    max_tokens: int
    max_chars: int
    lossless_png: bool
    default_prompt: str
    system_hint: str


MODE_CONFIGS: dict[str, SeeModeConfig] = {
    "fast": SeeModeConfig(
        name="fast",
        max_side=512,
        max_tokens=280,
        max_chars=1200,
        lossless_png=False,
        default_prompt="Give a fast 2-3 bullet summary of what is shown and note any obvious defect or blank area.",
        system_hint="Be concise and direct (2-4 short bullets).",
    ),
    "auto": SeeModeConfig(
        name="auto",
        max_side=1024,
        max_tokens=768,
        max_chars=2200,
        lossless_png=False,
        default_prompt="Describe this image clearly and concisely. Extract any visible text accurately.",
        system_hint="",
    ),
    "detailed": SeeModeConfig(
        name="detailed",
        max_side=1600,
        max_tokens=1600,
        max_chars=4200,
        lossless_png=False,
        default_prompt=(
            "Give a thorough, structured visual inspection: (1) overall subject & composition, "
            "(2) fine details (anatomy/hands/face/edges/materials or layout elements), "
            "(3) concrete defects or artifacts with exact locations, and (4) specific actionable fixes."
        ),
        system_hint="Be thorough, specific about locations/defects, and avoid vague praise.",
    ),
    "ocr": SeeModeConfig(
        name="ocr",
        max_side=2048,
        max_tokens=1400,
        max_chars=4000,
        lossless_png=True,
        default_prompt="Transcribe all visible text, code, numbers, and error messages verbatim preserving line order.",
        system_hint="Transcribe text accurately and verbatim without paraphrasing.",
    ),
    "ui": SeeModeConfig(
        name="ui",
        max_side=1440,
        max_tokens=1024,
        max_chars=3000,
        lossless_png=True,
        default_prompt=(
            "Audit this UI/web screenshot: check for blank/broken canvases, overlapping or clipped elements, "
            "unreadable contrast, broken layout/alignment, missing assets, and visible console/error text."
        ),
        system_hint="Focus on concrete UI/layout bugs, clipping, contrast, and broken rendering.",
    ),
    "3d": SeeModeConfig(
        name="3d",
        max_side=1280,
        max_tokens=1200,
        max_chars=3200,
        lossless_png=False,
        default_prompt=(
            "Inspect this 3D asset render critically: evaluate silhouette, proportions, face/eyes, "
            "hands/fingers, neck/wrist/ankle seams, hair drape, UV/texture artifacts, and roughness/lighting."
        ),
        system_hint="Critique 3D mesh geometry, anatomy, seams, and PBR materials concretely.",
    ),
    "diff": SeeModeConfig(
        name="diff",
        max_side=1440,
        max_tokens=1024,
        max_chars=3000,
        lossless_png=False,
        default_prompt="Compare image A (left) vs image B (right): list exact visual differences, improvements, and regressions.",
        system_hint="Compare A (left) and B (right) directly and specifically.",
    ),
    "meta": SeeModeConfig(
        name="meta",
        max_side=0,
        max_tokens=0,
        max_chars=1200,
        lossless_png=True,
        default_prompt="",
        system_hint="",
    ),
}


@dataclass
class SeeRequest:
    """Parsed structured request for `native_see`."""

    primary_path: str
    compare_path: str = ""
    mode: str = "auto"
    zoom: str = ""
    prompt: str = ""
    explicit_prompt: bool = False


def parse_see_request(arg: str) -> SeeRequest:
    """Parse flexible `see` arguments into a structured `SeeRequest`.

    Supports:
      - `shot.png` / `shot.png describe this` (legacy whitespace syntax)
      - `"path with spaces.png" question`
      - `@assets/hero.glb | detailed | zoom:hands | check fingers`
      - `a.png,b.png | diff | compare faces` or `a.png | compare:b.png | what changed`
      - `shot.png | fast` / `shot.png | ocr` / `shot.png | ui` / `shot.png | meta`
    """
    raw = (arg or "").strip()
    if not raw:
        return SeeRequest(primary_path="", mode="auto", prompt=MODE_CONFIGS["auto"].default_prompt)

    if "|" in raw:
        segs = [s.strip() for s in raw.split("|") if s.strip()]
        first = segs[0]
        # Allow leading mode token before path: `fast shot.png | ...`
        first_toks = first.split(None, 1)
        mode = "auto"
        path_raw = first
        if len(first_toks) == 2 and first_toks[0].lower() in _MODE_ALIASES and not Path(first_toks[0]).suffix:
            mode = _MODE_ALIASES[first_toks[0].lower()]
            path_raw = first_toks[1].strip()
        compare_path = ""
        zoom = ""
        prompt_parts: list[str] = []

        # Strip surrounding quotes and leading @ on path
        if len(path_raw) >= 2 and path_raw[0] == path_raw[-1] and path_raw[0] in ("'", '"'):
            path_raw = path_raw[1:-1].strip()
        path_raw = path_raw.lstrip("@").strip()
        if "," in path_raw and not Path(path_raw).exists():
            p_a, p_b = [x.strip().lstrip("@") for x in path_raw.split(",", 1)]
            if p_a and p_b:
                path_raw = p_a
                compare_path = p_b
                if mode == "auto":
                    mode = "diff"

        for seg in segs[1:]:
            low = seg.lower()
            if low in _MODE_ALIASES:
                mode = _MODE_ALIASES[low]
            elif low.startswith("mode:"):
                cand = _MODE_ALIASES.get(low.split(":", 1)[1].strip(), "")
                if cand:
                    mode = cand
            elif low.startswith(("zoom:", "crop:", "view:", "angle:")):
                zoom = seg.split(":", 1)[1].strip().lower()
            elif low.startswith(("compare:", "vs:", "diff:")):
                compare_path = seg.split(":", 1)[1].strip().lstrip("@")
                if mode == "auto":
                    mode = "diff"
            else:
                prompt_parts.append(seg)

        user_prompt = " | ".join(prompt_parts).strip()
        # Default to `3d` mode automatically when inspecting a 3D mesh file directly unless overridden
        if mode == "auto" and Path(path_raw).suffix.lower() in MESH_EXTS:
            mode = "3d"
        cfg = MODE_CONFIGS[mode]
        final_prompt = user_prompt or cfg.default_prompt
        if user_prompt and cfg.system_hint and mode in ("fast", "detailed", "ocr", "ui", "3d", "diff"):
            final_prompt = f"{user_prompt}\n({cfg.system_hint})"
        return SeeRequest(
            primary_path=path_raw,
            compare_path=compare_path,
            mode=mode,
            zoom=zoom,
            prompt=final_prompt,
            explicit_prompt=bool(user_prompt),
        )

    # Non-pipe legacy syntax: `"path" question` or `path [mode] [question]`
    if raw[0] in ('"', "'"):
        q = raw[0]
        end_q = raw.find(q, 1)
        if end_q != -1:
            path_raw = raw[1:end_q].lstrip("@").strip()
            rest = raw[end_q + 1 :].strip()
        else:
            path_raw = raw[1:].lstrip("@").strip()
            rest = ""
    else:
        parts = raw.split(None, 1)
        first_tok = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""
        if first_tok.lower() in _MODE_ALIASES and rest and not Path(first_tok).suffix:
            # e.g. `see fast shot.png check hands`
            mode = _MODE_ALIASES[first_tok.lower()]
            rparts = rest.split(None, 1)
            path_raw = rparts[0].lstrip("@").strip()
            user_prompt = rparts[1].strip() if len(rparts) > 1 else ""
            cfg = MODE_CONFIGS[mode]
            final_prompt = user_prompt or cfg.default_prompt
            if user_prompt and cfg.system_hint:
                final_prompt = f"{user_prompt}\n({cfg.system_hint})"
            return SeeRequest(
                primary_path=path_raw,
                mode=mode,
                prompt=final_prompt,
                explicit_prompt=bool(user_prompt),
            )
        path_raw = first_tok.lstrip("@").strip()

    compare_path = ""
    mode = "auto"
    if "," in path_raw and not Path(path_raw).exists():
        p_a, p_b = [x.strip().lstrip("@") for x in path_raw.split(",", 1)]
        if p_a and p_b:
            path_raw = p_a
            compare_path = p_b
            mode = "diff"
    if mode == "auto" and Path(path_raw).suffix.lower() in MESH_EXTS:
        mode = "3d"
    cfg = MODE_CONFIGS[mode]
    final_prompt = rest or cfg.default_prompt
    if rest and cfg.system_hint and mode in ("3d", "diff"):
        final_prompt = f"{rest}\n({cfg.system_hint})"
    return SeeRequest(
        primary_path=path_raw,
        compare_path=compare_path,
        mode=mode,
        prompt=final_prompt,
        explicit_prompt=bool(rest),
    )


def inspect_image_meta(img_path: Path) -> dict[str, Any]:
    """Compute instant 0-LLM metadata & blank/solid-canvas diagnostics for an image."""
    stat_bytes = img_path.stat().st_size if img_path.is_file() else 0
    info: dict[str, Any] = {
        "path": str(img_path),
        "bytes": stat_bytes,
        "width": 0,
        "height": 0,
        "format": img_path.suffix.lstrip(".").upper(),
        "mode": "",
        "is_blank": False,
        "alpha_pct": 100.0,
        "mean_luma": 0.0,
        "std_luma": 0.0,
    }
    if _PilImage is None or not img_path.is_file():
        return info
    try:
        with _PilImage.open(img_path) as im:
            w, h = im.size
            info["width"] = int(w)
            info["height"] = int(h)
            info["format"] = str(im.format or info["format"])
            info["mode"] = str(im.mode)
            small = im.resize((min(128, max(1, w)), min(128, max(1, h))))
            def _flat_pixels(band: Any) -> list[int]:
                fn = getattr(band, "get_flattened_data", None)
                return list(fn() if callable(fn) else band.getdata())

            if small.mode in ("RGBA", "LA"):
                alpha_ch = _flat_pixels(small.getchannel("A"))
                if alpha_ch:
                    opaque = sum(1 for a in alpha_ch if a > 16)
                    info["alpha_pct"] = round(100.0 * opaque / len(alpha_ch), 1)
            gray = _flat_pixels(small.convert("L"))
            if gray:
                mean = sum(gray) / len(gray)
                var = sum((x - mean) ** 2 for x in gray) / len(gray)
                std = var ** 0.5
                info["mean_luma"] = round(mean, 1)
                info["std_luma"] = round(std, 1)
                if std < 2.0 and w >= 16 and h >= 16:
                    info["is_blank"] = True
    except Exception:
        pass
    return info


def format_image_meta(meta: dict[str, Any]) -> str:
    """Format instant image metadata into a compact, agent-readable line."""
    dims = f"{meta['width']}x{meta['height']}" if meta.get("width") else "unknown-size"
    parts = [
        f"[see:meta] {Path(meta['path']).name}",
        dims,
        str(meta.get("format") or "?"),
        str(meta.get("mode") or "?"),
        f"{meta.get('bytes', 0)}B",
        f"luma={meta.get('mean_luma', 0.0)}±{meta.get('std_luma', 0.0)}",
    ]
    if meta.get("mode") in ("RGBA", "LA"):
        parts.append(f"opaque={meta.get('alpha_pct', 100.0)}%")
    if meta.get("is_blank"):
        parts.append("WARNING: uniform/blank canvas detected")
    return " | ".join(parts)


_NAMED_CROPS: dict[str, tuple[float, float, float, float]] = {
    "top": (0.0, 0.0, 1.0, 0.50),
    "bottom": (0.0, 0.50, 1.0, 1.0),
    "left": (0.0, 0.0, 0.50, 1.0),
    "right": (0.50, 0.0, 1.0, 1.0),
    "center": (0.20, 0.20, 0.80, 0.80),
    "face": (0.25, 0.0, 0.75, 0.36),
    "head": (0.22, 0.0, 0.78, 0.38),
    "hands": (0.0, 0.22, 1.0, 0.68),
    "hand_l": (0.58, 0.20, 1.0, 0.68),
    "hand_r": (0.0, 0.20, 0.42, 0.68),
    "feet": (0.20, 0.68, 0.80, 1.0),
    "top-left": (0.0, 0.0, 0.55, 0.55),
    "top-right": (0.45, 0.0, 1.0, 0.55),
    "bottom-left": (0.0, 0.45, 0.55, 1.0),
    "bottom-right": (0.45, 0.45, 1.0, 1.0),
}


def _resolve_crop_box(zoom: str) -> tuple[float, float, float, float] | None:
    z = (zoom or "").strip().lower()
    if not z:
        return None
    if z in _NAMED_CROPS:
        return _NAMED_CROPS[z]
    if "," in z:
        toks = [t.strip() for t in z.split(",")]
        if len(toks) == 4:
            try:
                x0, y0, x1, y1 = [max(0.0, min(1.0, float(t))) for t in toks]
                if x1 > x0 + 0.02 and y1 > y0 + 0.02:
                    return (x0, y0, x1, y1)
            except ValueError:
                return None
    return None


def prepare_vision_payload(
    img_path: Path,
    *,
    mode: str = "auto",
    zoom: str = "",
    compare_path: Path | None = None,
    max_side_override: int | None = None,
) -> tuple[bytes, str]:
    """Crop, optionally side-by-side composite, resize, and encode image bytes for the chosen `see` mode."""
    cfg = MODE_CONFIGS.get(mode, MODE_CONFIGS["auto"])
    max_side = max_side_override if max_side_override is not None else cfg.max_side
    crop_box = _resolve_crop_box(zoom)

    if _PilImage is not None:
        try:
            with _PilImage.open(img_path) as raw_a:
                if getattr(raw_a, "is_animated", False) and not crop_box and compare_path is None:
                    return img_path.read_bytes(), mimetypes.guess_type(str(img_path))[0] or "image/gif"
                im_a = raw_a.copy()
            if crop_box is not None:
                wa, ha = im_a.size
                im_a = im_a.crop(
                    (
                        int(round(crop_box[0] * wa)),
                        int(round(crop_box[1] * ha)),
                        max(1, int(round(crop_box[2] * wa))),
                        max(1, int(round(crop_box[3] * ha))),
                    )
                )

            if compare_path is not None and compare_path.is_file():
                with _PilImage.open(compare_path) as raw_b:
                    im_b = raw_b.copy()
                if crop_box is not None:
                    wb, hb = im_b.size
                    im_b = im_b.crop(
                        (
                            int(round(crop_box[0] * wb)),
                            int(round(crop_box[1] * hb)),
                            max(1, int(round(crop_box[2] * wb))),
                            max(1, int(round(crop_box[3] * hb))),
                        )
                    )
                target_h = min(max(im_a.height, im_b.height), max(512, max_side // 2 if max_side else 720))
                def _fit_h(im_x):
                    sc = target_h / float(max(1, im_x.height))
                    return im_x.convert("RGB").resize((max(1, int(round(im_x.width * sc))), target_h), _PilImage.Resampling.LANCZOS)
                ra = _fit_h(im_a)
                rb = _fit_h(im_b)
                bar_h = 26
                gap = 8
                canvas = _PilImage.new("RGB", (ra.width + rb.width + gap, target_h + bar_h), (28, 30, 36))
                canvas.paste(ra, (0, bar_h))
                canvas.paste(rb, (ra.width + gap, bar_h))
                if _PilDraw is not None:
                    draw = _PilDraw.Draw(canvas)
                    draw.text((8, 6), f"A: {img_path.name[:34]}", fill=(235, 240, 245))
                    draw.text((ra.width + gap + 8, 6), f"B: {compare_path.name[:34]}", fill=(235, 240, 245))
                im_out = canvas
            else:
                im_out = im_a

            w, h = im_out.size
            if max_side > 0 and max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                im_out = im_out.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    _PilImage.Resampling.LANCZOS,
                )

            buf = io.BytesIO()
            if cfg.lossless_png:
                im_out.convert("RGB" if im_out.mode == "P" else im_out.mode).save(buf, format="PNG", optimize=True)
                return buf.getvalue(), "image/png"
            # Composite RGBA onto neutral studio gray when converting to JPEG so transparent cutouts read clearly.
            if im_out.mode in ("RGBA", "LA", "P"):
                rgba = im_out.convert("RGBA")
                bg = _PilImage.new("RGB", rgba.size, (192, 196, 204))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                im_rgb = bg
            else:
                im_rgb = im_out.convert("RGB")
            q = 82 if mode == "fast" else 92
            im_rgb.save(buf, format="JPEG", quality=q, optimize=True)
            return buf.getvalue(), "image/jpeg"
        except Exception:
            pass

    mime = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
    return img_path.read_bytes(), mime


_BLENDER_SEE_3D_SCRIPT = r'''
import sys
import tempfile
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
mesh_in = Path(argv[0])
out_png = Path(argv[1])
zoom = (argv[2] if len(argv) > 2 else "").strip().lower()
res = max(256, min(1024, int(argv[3]) if len(argv) > 3 else 512))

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
objs = [o for o in scene.objects if o.type == "MESH"]
if not objs:
    raise RuntimeError(f"No mesh objects in {mesh_in}")
rig = next((o for o in scene.objects if o.type == "ARMATURE"), None)

world = bpy.data.worlds.new("World")
scene.world = world
if world.use_nodes and world.node_tree.nodes.get("Background"):
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.16, 0.18, 0.22, 1.0)

corners = [o.matrix_world @ Vector(b) for o in objs for b in o.bound_box]
bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
ctr = (bmin + bmax) * 0.5
ext_v = bmax - bmin
H = max(0.2, ext_v.z)
W = max(0.2, ext_v.x)
frame_r = max(ext_v.length * 0.5, max(ext_v.x, ext_v.y, ext_v.z) * 0.70)

for nm, loc, en in (
    ("Key", ctr + Vector((frame_r * 2.8, -frame_r * 2.8, frame_r * 3.0)), 460.0 * max(1.0, frame_r * frame_r)),
    ("Fill", ctr + Vector((-frame_r * 2.8, -frame_r * 1.8, frame_r * 1.8)), 170.0 * max(1.0, frame_r * frame_r)),
    ("Rim", ctr + Vector((0.0, frame_r * 3.2, frame_r * 2.5)), 210.0 * max(1.0, frame_r * frame_r)),
):
    ld = bpy.data.lights.new(nm, "AREA")
    ld.energy = en
    lo = bpy.data.objects.new(nm, ld)
    col.objects.link(lo)
    lo.location = loc

cam_d = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_d)
col.objects.link(cam)
scene.camera = cam

avail = {item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH", "CYCLES"):
    if cand in avail:
        scene.render.engine = cand
        break
scene.render.image_settings.file_format = "PNG"

def _hand_target(side: str):
    if rig is not None and side in rig.data.bones:
        return rig.matrix_world @ rig.data.bones[side].head_local
    sx = 1.0 if side == "hand_l" else -1.0
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    arm_pts = [p for p in pts if (bmin.z + 0.30 * H <= p.z <= bmin.z + 0.85 * H) and ((p.x - ctr.x) * sx > 0.20 * W)]
    if arm_pts:
        x_ext = max(arm_pts, key=lambda p: p.x * sx).x
        tip = [p for p in arm_pts if abs(p.x - x_ext) <= 0.12 * H]
        return Vector((sum(p.x for p in tip)/len(tip), sum(p.y for p in tip)/len(tip), sum(p.z for p in tip)/len(tip)))
    return Vector((ctr.x + sx * 0.42 * W, ctr.y, bmin.z + 0.62 * H))

def _render_grid(views, tile_px: int):
    scene.render.resolution_x = tile_px
    scene.render.resolution_y = tile_px
    cols = 2
    rows = 2 if len(views) > 2 else 1
    grid = np.zeros((tile_px * rows, tile_px * cols, 4), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="gin_see3d_") as tdir:
        for idx, (tag, target, pos) in enumerate(views[:4]):
            tp = Path(tdir) / f"{tag}.png"
            cam.location = pos
            cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(tp)
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(str(tp))
            px = np.asarray(im.pixels, dtype=np.float32).reshape(tile_px, tile_px, 4)
            r_idx = (rows - 1) - (idx // cols)
            c_idx = idx % cols
            grid[r_idx * tile_px : (r_idx + 1) * tile_px, c_idx * tile_px : (c_idx + 1) * tile_px] = px
            bpy.data.images.remove(im)
    sheet = bpy.data.images.new("See3D", width=tile_px * cols, height=tile_px * rows, alpha=True)
    sheet.pixels.foreach_set(grid.ravel())
    sheet.filepath_raw = str(out_png)
    sheet.file_format = "PNG"
    sheet.save()

if zoom in ("face", "head"):
    ft = Vector((ctr.x, ctr.y, bmax.z - 0.13 * H))
    _render_grid(
        [
            ("front", ft, ft + Vector((0.0, -0.40 * H, 0.02 * H))),
            ("3q", ft, ft + Vector((0.20 * H, -0.36 * H, 0.04 * H))),
            ("side", ft, ft + Vector((0.40 * H, -0.02 * H, 0.02 * H))),
            ("back", ft, ft + Vector((0.0, 0.42 * H, 0.04 * H))),
        ],
        max(256, res // 2),
    )
elif zoom == "hands":
    hl = _hand_target("hand_l")
    hr = _hand_target("hand_r")
    _render_grid(
        [
            ("hand_l_front", hl, hl + Vector((0.0, -0.26 * H, 0.12 * H))),
            ("hand_r_front", hr, hr + Vector((0.0, -0.26 * H, 0.12 * H))),
            ("hand_l_top", hl, hl + Vector((0.04 * H, -0.08 * H, 0.28 * H))),
            ("hand_r_top", hr, hr + Vector((-0.04 * H, -0.08 * H, 0.28 * H))),
        ],
        max(256, res // 2),
    )
elif zoom in ("hand_l", "hand_r"):
    ht = _hand_target(zoom)
    sx = 1.0 if zoom == "hand_l" else -1.0
    _render_grid(
        [
            ("front", ht, ht + Vector((0.0, -0.24 * H, 0.10 * H))),
            ("top", ht, ht + Vector((sx * 0.04 * H, -0.04 * H, 0.26 * H))),
        ],
        max(256, res // 2),
    )
elif zoom == "feet":
    ft = Vector((ctr.x, ctr.y, bmin.z + 0.09 * H))
    _render_grid(
        [
            ("front", ft, ft + Vector((0.0, -0.45 * H, 0.10 * H))),
            ("side", ft, ft + Vector((0.45 * H, -0.05 * H, 0.10 * H))),
        ],
        max(256, res // 2),
    )
elif zoom in ("front", "back", "left", "right", "top"):
    offsets = {
        "front": Vector((0.0, -frame_r * 2.4, frame_r * 0.25)),
        "back": Vector((0.0, frame_r * 2.4, frame_r * 0.25)),
        "left": Vector((frame_r * 2.4, 0.0, frame_r * 0.25)),
        "right": Vector((-frame_r * 2.4, 0.0, frame_r * 0.25)),
        "top": Vector((0.0, -frame_r * 0.6, frame_r * 2.6)),
    }
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    cam.location = ctr + offsets[zoom]
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
else:
    _render_grid(
        [
            ("front", ctr, ctr + Vector((0.0, -frame_r * 2.4, frame_r * 0.25))),
            ("3q", ctr, ctr + Vector((frame_r * 2.0, -frame_r * 2.0, frame_r * 0.75))),
            ("side", ctr, ctr + Vector((frame_r * 2.4, 0.0, frame_r * 0.25))),
            ("back", ctr, ctr + Vector((0.0, frame_r * 2.4, frame_r * 0.25))),
        ],
        max(256, res // 2),
    )
'''


def render_mesh_for_see(
    mesh_path: Path,
    out_png: Path,
    *,
    zoom: str = "",
    res: int = 768,
    blender_bin: str | None = None,
) -> tuple[bool, str]:
    """Render a 3D mesh (.glb/.gltf/.obj/.stl) to PNG (turnaround or targeted closeup) for `see`."""
    eff_blender = blender_bin or shutil.which("blender")
    if not eff_blender:
        return False, "blender binary not found on PATH to render 3D mesh for see"
    if not mesh_path.is_file():
        return False, f"3D mesh not found: {mesh_path}"
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_see3d_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_SEE_3D_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [
                eff_blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
                "--",
                str(mesh_path),
                str(out_png),
                (zoom or "").strip().lower(),
                str(max(256, min(1024, int(res)))),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except Exception as exc:
        return False, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_png.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-260:]
        return False, f"3D render for see failed: {err}"
    return True, str(out_png)
