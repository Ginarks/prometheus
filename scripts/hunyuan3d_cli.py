#!/usr/bin/env python3
"""Headless Text/Image -> textured 3D mesh CLI wrapper around Hunyuan3D-2.1.

Loads shape diffusion (`hy3dshape`) and PBR multiview paint (`hy3dpaint`) sequentially
so both stages fit cleanly inside ~16 GiB VRAM once the active LLM yields GPU memory.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types


def _resolve_repo_dir(explicit: str = "") -> Path:
    cand = (
        explicit
        or os.environ.get("GIN_3D_REPO_DIR")
        or os.environ.get("GIN_HUNYUAN3D_DIR")
        or "~/Hunyuan3D-2.1"
    ).strip()
    return Path(os.path.expanduser(cand)).resolve()


def _apply_hf_privacy_guard(require_vpn: str | None = None) -> bool:
    """Enforce telemetry-off and fail-closed HF Hub offline/Tor proxy policy before ML imports."""
    import importlib.util

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    eff_vpn = (
        os.environ.get("GIN_REQUIRE_VPN", "") if require_vpn is None else require_vpn
    ).strip().lower() or "off"
    if eff_vpn == "off":
        return False
    root_dir = str(Path(__file__).resolve().parent.parent)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    ok_vpn = False
    try:
        from engine.remote import verify_vpn_guard
        ok_vpn, _ = verify_vpn_guard(eff_vpn)
    except Exception:
        ok_vpn = False
    if eff_vpn == "tor":
        if ok_vpn and importlib.util.find_spec("socks") is not None:
            tor_proxy = os.environ.get("GIN_WEB_PROXY", "").strip() or "socks5h://127.0.0.1:9050"
            os.environ["ALL_PROXY"] = tor_proxy
            os.environ["HTTP_PROXY"] = tor_proxy
            os.environ["HTTPS_PROXY"] = tor_proxy
            return False
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return True
    if not ok_vpn:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return True
    return False


def _install_runtime_shims() -> None:
    """Install in-process compatibility shims for Python 3.14 / transformers 5.x / diffusers 0.43+."""
    if "bpy" not in sys.modules:
        sys.modules["bpy"] = types.ModuleType("bpy")

    if "pytorch_lightning" not in sys.modules:
        pl_mod = types.ModuleType("pytorch_lightning")

        class _DummyModule:
            pass

        pl_mod.LightningModule = _DummyModule
        pl_mod.Callback = _DummyModule
        pl_mod.Trainer = _DummyModule
        sys.modules["pytorch_lightning"] = pl_mod

    import torch.nn as nn

    if not getattr(nn.Module.load_state_dict, "_gin_dinov2_patched", False):
        orig_load_sd = nn.Module.load_state_dict

        def _patched_load_sd(self, state_dict, strict=True, assign=False):
            if isinstance(state_dict, dict) and any(".attention.attention.query." in k for k in state_dict):
                remapped = {}
                for k, v in state_dict.items():
                    nk = (
                        k.replace(".attention.attention.query.", ".attention.q_proj.")
                        .replace(".attention.attention.key.", ".attention.k_proj.")
                        .replace(".attention.attention.value.", ".attention.v_proj.")
                        .replace(".attention.output.dense.", ".attention.o_proj.")
                    )
                    remapped[nk] = v
                state_dict = remapped
            return orig_load_sd(self, state_dict, strict=strict, assign=assign)

        _patched_load_sd._gin_dinov2_patched = True  # type: ignore[attr-defined]
        nn.Module.load_state_dict = _patched_load_sd  # type: ignore[method-assign]

    from diffusers import DiffusionPipeline

    orig_fp = DiffusionPipeline.from_pretrained.__func__
    if not getattr(orig_fp, "_gin_trust_patched", False):

        @classmethod
        def _patched_fp(cls, pretrained_model_name_or_path, *args, **kwargs):
            if "custom_pipeline" in kwargs and "trust_remote_code" not in kwargs:
                kwargs["trust_remote_code"] = True
            return orig_fp(cls, pretrained_model_name_or_path, *args, **kwargs)

        orig_fp._gin_trust_patched = True  # type: ignore[attr-defined]
        DiffusionPipeline.from_pretrained = _patched_fp

    import torch
    import torch.nn.functional as F

    if not getattr(F.scaled_dot_product_attention, "_gin_sdpa_patched", False):
        orig_sdpa = F.scaled_dot_product_attention

        def _patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
            # ROCm/Flash SDPA rejects head_dim_qk != head_dim_v (e.g. PBR value concat = 2*D),
            # falling back to an O(N^2) math buffer (~5.6 GiB). Splitting V restores Flash SDPA
            # with identical math output.
            dq = query.shape[-1]
            dv = value.shape[-1]
            if dv > dq and dv % dq == 0:
                chunks = [
                    orig_sdpa(query, key, vc, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
                    for vc in value.split(dq, dim=-1)
                ]
                return torch.cat(chunks, dim=-1)
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

        _patched_sdpa._gin_sdpa_patched = True  # type: ignore[attr-defined]
        F.scaled_dot_product_attention = _patched_sdpa

    if not getattr(torch.matmul, "_gin_mm_patched", False):
        orig_tensor_matmul = torch.Tensor.__matmul__
        orig_torch_matmul = torch.matmul

        def _chunked_matmul(a, b, orig_fn):
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.is_cuda and a.ndim == 2 and b.ndim == 2 and a.shape[0] > 262144:
                return torch.cat([orig_fn(a[i : i + 262144], b) for i in range(0, a.shape[0], 262144)], dim=0)
            return orig_fn(a, b)

        def _safe_tensor_matmul(self, other):
            return _chunked_matmul(self, other, orig_tensor_matmul)

        def _safe_torch_matmul(input, other, *, out=None):
            if out is not None:
                return orig_torch_matmul(input, other, out=out)
            return _chunked_matmul(input, other, orig_torch_matmul)

        _safe_torch_matmul._gin_mm_patched = True  # type: ignore[attr-defined]
        torch.Tensor.__matmul__ = _safe_tensor_matmul  # type: ignore[method-assign]
        torch.matmul = _safe_torch_matmul  # type: ignore[assignment]


def _decimate_mesh_obj(
    mesh_path: str,
    remesh_path: str,
    target_count: int = 50000,
    roi_focus: bool = False,
) -> None:
    """Clean disconnected floaters/non-manifold edges and decimate smoothly (protecting head/hands when roi_focus)."""
    import numpy as np
    import pymeshlab
    import trimesh

    ms = pymeshlab.MeshSet()
    if str(mesh_path).endswith(".glb"):
        ms.load_new_mesh(str(mesh_path), load_in_a_single_layer=True)
    else:
        ms.load_new_mesh(str(mesh_path))

    for fn in (
        "meshing_remove_duplicate_vertices",
        "meshing_remove_duplicate_faces",
        "meshing_repair_non_manifold_edges",
    ):
        try:
            getattr(ms, fn)()
        except Exception:
            pass
    try:
        ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(3.0))
    except Exception:
        pass
    try:
        ms.apply_coord_taubin_smoothing(lambda_=0.35, mu=-0.37, stepsmoothnum=2)
    except Exception:
        pass
    try:
        cur_faces = ms.current_mesh().face_number()
        if cur_faces > int(target_count):
            # Two-stage ROI-protected decimation: decimate non-ROI body first so face & fingers retain 2-3x density.
            if roi_focus and cur_faces > int(target_count * 1.25):
                try:
                    vm = ms.current_mesh().vertex_matrix()
                    vmin = vm.min(axis=0)
                    vmax = vm.max(axis=0)
                    h = float(vmax[1] - vmin[1])
                    w = float(vmax[0] - vmin[0])
                    d = float(vmax[2] - vmin[2])
                    if h > 1e-4 and h >= max(d * 1.15, w * 0.72):
                        cx = 0.5 * float(vmin[0] + vmax[0])
                        head_y = float(vmax[1] - 0.22 * h)
                        head_x = 0.36 * max(w, h * 0.5)
                        cond_parts = [f"(y >= {head_y:.6f} && abs(x - ({cx:.6f})) <= {head_x:.6f})"]
                        if w >= 0.48 * h:
                            ay0 = float(vmin[1] + 0.32 * h)
                            ay1 = float(vmax[1] - 0.14 * h)
                            arm_pts = vm[(vm[:, 1] >= ay0) & (vm[:, 1] <= ay1)]
                            if arm_pts.shape[0] >= 48:
                                ax_min = float(arm_pts[:, 0].min())
                                ax_max = float(arm_pts[:, 0].max())
                                cond_parts.append(
                                    f"(y >= {ay0:.6f} && y <= {ay1:.6f} && "
                                    f"(x <= {ax_min + 0.135 * h:.6f} || x >= {ax_max - 0.135 * h:.6f}))"
                                )
                        non_roi_cond = "!(" + " || ".join(cond_parts) + ")"
                        ms.compute_selection_by_condition_per_vertex(condselect=non_roi_cond)
                        ms.compute_selection_transfer_vertex_to_face(inclusive=True)
                        # Reserve ~42% of final face budget for ROI zones by pulling body faces down first.
                        body_target = max(int(target_count * 0.58), int(cur_faces - max(int(target_count * 0.85), int(cur_faces * 0.35))))
                        if body_target < cur_faces:
                            ms.meshing_decimation_quadric_edge_collapse(
                                targetfacenum=int(body_target),
                                preservenormal=True,
                                preservetopology=True,
                                optimalplacement=True,
                                qualitythr=0.5,
                                selected=True,
                            )
                        ms.set_selection_none(allfaces=True, allverts=True)
                except Exception:
                    try:
                        ms.set_selection_none(allfaces=True, allverts=True)
                    except Exception:
                        pass

            if ms.current_mesh().face_number() > int(target_count):
                ms.meshing_decimation_quadric_edge_collapse(
                    targetfacenum=int(target_count),
                    preservenormal=True,
                    preservetopology=True,
                    optimalplacement=True,
                    qualitythr=0.55 if roi_focus else 0.5,
                )
            tmp_obj = str(remesh_path).replace(".glb", ".obj")
            ms.save_current_mesh(tmp_obj, save_textures=False)
            if str(remesh_path) != tmp_obj:
                trimesh.load(tmp_obj, force="mesh").export(str(remesh_path))
            return
    except Exception:
        pass

    tmp_obj = str(remesh_path).replace(".glb", ".obj")
    ms.save_current_mesh(tmp_obj, save_textures=False)

    loaded = trimesh.load(tmp_obj, force="mesh")
    if len(loaded.faces) > target_count:
        try:
            from fast_simplification import simplify

            verts, faces = simplify(
                points=loaded.vertices.view(np.ndarray),
                triangles=loaded.faces.view(np.ndarray),
                target_count=int(target_count),
            )
            loaded = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        except Exception:
            loaded = loaded.simplify_quadric_decimation(face_count=int(target_count))
    loaded.export(str(remesh_path))


def _offload_unused_paint_models(paint_pipe) -> None:
    """Keep heavy encoders & upscaler off GPU when idle (~3+ GiB VRAM saved for multiview UNet denoising)."""
    import torch

    models = getattr(paint_pipe, "models", {}) or {}
    sup = models.get("super_model")
    if sup is not None:
        up = getattr(sup, "upsampler", None)
        if up is not None and getattr(up, "tile", 0) == 0:
            try:
                up.tile = 256
                up.tile_pad = 16
            except Exception:
                pass
        _wrap_module_offload(sup, "cuda")

    mv = models.get("multiview_model")
    if mv is None:
        return
    pl = getattr(mv, "pipeline", None)
    if pl is not None:
        for fn_name in ("enable_vae_slicing", "enable_vae_tiling"):
            fn = getattr(pl, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        for attr in ("text_encoder", "image_encoder"):
            sub = getattr(pl, attr, None)
            if sub is not None and hasattr(sub, "to"):
                _wrap_module_offload(sub, getattr(mv, "device", "cuda"))

    dino = getattr(mv, "dino_v2", None)
    if dino is not None:
        _wrap_module_offload(dino, getattr(mv, "device", "cuda"))
    torch.cuda.empty_cache()


def _wrap_module_offload(mod, target_device) -> None:
    import torch

    def _move(dev):
        if hasattr(mod, "to"):
            mod.to(dev)
        elif hasattr(mod, "model") and hasattr(mod.model, "to"):
            mod.model.to(dev)
        elif hasattr(mod, "upsampler") and hasattr(getattr(mod.upsampler, "model", None), "to"):
            mod.upsampler.model.to(dev)
            mod.upsampler.device = torch.device(dev)

    try:
        _move("cpu")
    except Exception:
        return

    if hasattr(mod, "forward") and callable(mod.forward):
        orig_fn = mod.forward
        target_obj = mod
        attr_name = "forward"
    elif hasattr(mod, "upsampler") and hasattr(mod.upsampler, "enhance") and callable(mod.upsampler.enhance):
        # `imageSuperNet` defines `__call__` on the class, which Python bypasses instance-level
        # `__dict__["__call__"]` overrides for; wrapping `upsampler.enhance` runs on GPU reliably.
        orig_fn = mod.upsampler.enhance
        target_obj = mod.upsampler
        attr_name = "enhance"
    else:
        _move(target_device)
        return

    def _cpu_offloaded_call(*args, **kwargs):
        _move(target_device)
        try:
            return orig_fn(*args, **kwargs)
        finally:
            _move("cpu")
            torch.cuda.empty_cache()

    setattr(target_obj, attr_name, _cpu_offloaded_call)


_BLENDER_CONVERT_EXPR = """
import sys, bpy
from mathutils import Vector
src, dst = sys.argv[-2], sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=src)
bpy.ops.object.select_all(action='DESELECT')
mesh_obs = [ob for ob in bpy.context.scene.objects if ob.type == 'MESH']
for ob in mesh_obs:
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
if mesh_obs:
    bpy.context.view_layer.update()
    bpy.ops.object.shade_smooth()
    min_x = min((ob.matrix_world @ Vector(b)).x for ob in mesh_obs for b in ob.bound_box)
    max_x = max((ob.matrix_world @ Vector(b)).x for ob in mesh_obs for b in ob.bound_box)
    min_y = min((ob.matrix_world @ Vector(b)).y for ob in mesh_obs for b in ob.bound_box)
    max_y = max((ob.matrix_world @ Vector(b)).y for ob in mesh_obs for b in ob.bound_box)
    min_z = min((ob.matrix_world @ Vector(b)).z for ob in mesh_obs for b in ob.bound_box)
    off = Vector((-(min_x + max_x) * 0.5, -(min_y + max_y) * 0.5, -min_z))
    for ob in mesh_obs:
        ob.location += off
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for mat in bpy.data.materials:
    if mat.use_nodes and mat.node_tree:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            if 'Specular IOR Level' in bsdf.inputs:
                inp = bsdf.inputs['Specular IOR Level']
                if not inp.is_linked and inp.default_value > 0.22:
                    inp.default_value = 0.22
            if 'Roughness' in bsdf.inputs:
                rinp = bsdf.inputs['Roughness']
                if not rinp.is_linked and rinp.default_value < 0.55:
                    rinp.default_value = 0.62
ext = dst.lower().rsplit('.', 1)[-1]
if ext == 'glb':
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', use_selection=True)
elif ext == 'gltf':
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLTF_SEPARATE', use_selection=True)
elif ext == 'stl':
    if hasattr(bpy.ops.wm, 'stl_export'):
        bpy.ops.wm.stl_export(filepath=dst, export_selected_objects=True)
    else:
        bpy.ops.export_mesh.stl(filepath=dst, use_selection=True)
else:
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', use_selection=True)
"""


def _tight_crop_square_rgba(im, *, pad_ratio: float = 0.06):
    """Crop transparent margins tightly and center subject in a square RGBA canvas."""
    import numpy as np
    from PIL import Image

    if im.mode != "RGBA":
        return im
    arr = np.asarray(im)
    ys, xs = np.where(arr[..., 3] > 16)
    if ys.size == 0 or xs.size == 0:
        return im
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = im.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    side = max(cw, ch)
    pad = max(8, int(round(side * max(0.0, float(pad_ratio)))))
    canvas_side = side + 2 * pad
    canvas = Image.new("RGBA", (canvas_side, canvas_side), (255, 255, 255, 0))
    canvas.paste(cropped, ((canvas_side - cw) // 2, (canvas_side - ch) // 2))
    return canvas


def _calibrate_pbr_maps(obj_path: Path, *, min_dielectric_roughness: int = 108) -> None:
    """Lift overly low baked roughness on non-metallic regions so skin/cloth avoid wet-plastic sheen."""
    import numpy as np
    from PIL import Image

    rough_path = next(
        (obj_path.with_name(obj_path.stem + f"_roughness{ext}") for ext in (".png", ".jpg") if obj_path.with_name(obj_path.stem + f"_roughness{ext}").is_file()),
        None,
    )
    if rough_path is None:
        return
    r_im = Image.open(rough_path)
    r_arr = np.asarray(r_im, dtype=np.uint8).copy()
    metal_path = next(
        (obj_path.with_name(obj_path.stem + f"_metallic{ext}") for ext in (".png", ".jpg") if obj_path.with_name(obj_path.stem + f"_metallic{ext}").is_file()),
        None,
    )
    if metal_path is not None:
        m_arr = np.asarray(Image.open(metal_path).resize(r_im.size), dtype=np.uint8)
        m_scalar = m_arr[..., 0] if m_arr.ndim == 3 else m_arr
        dielectric = m_scalar < 48
        if r_arr.ndim == 3:
            r_arr[dielectric] = np.maximum(r_arr[dielectric], int(min_dielectric_roughness))
        else:
            r_arr[dielectric] = np.maximum(r_arr[dielectric], int(min_dielectric_roughness))
    else:
        r_arr = np.maximum(r_arr, int(min_dielectric_roughness))
    Image.fromarray(r_arr, mode=r_im.mode).save(rough_path)


def _discover_reference_images(
    primary_img: Path,
    *,
    refs_dir: str = "",
    ref_images: list[str] | None = None,
    max_refs: int = 4,
) -> list[Path]:
    """Collect ordered deduplicated reference images with `primary_img` (or front view) first."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.expanduser().resolve()
        except OSError:
            return
        if rp.is_file() and rp.suffix.lower() in exts and rp not in seen:
            seen.add(rp)
            candidates.append(rp)

    _add(primary_img)
    for raw in ref_images or []:
        if str(raw).strip():
            _add(Path(str(raw).strip()))
    if refs_dir.strip():
        d = Path(os.path.expanduser(refs_dir.strip())).resolve()
        if d.is_dir():
            files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts]
            files.sort(key=lambda p: (0 if "front" in p.stem.lower() else (1 if "side" in p.stem.lower() else (2 if "back" in p.stem.lower() else 3)), p.name.lower()))
            for fp in files:
                _add(fp)
    return candidates[: max(1, int(max_refs))]


def _load_segmented_reference(path: Path, bg_remover: Any = None):
    """Open an image, strip opaque background if needed, and tightly center-crop RGBA."""
    from PIL import Image

    im = Image.open(path)
    if im.mode != "RGBA":
        if bg_remover is None:
            from hy3dshape.rembg import BackgroundRemover

            bg_remover = BackgroundRemover()
        im = bg_remover(im)
    return _tight_crop_square_rgba(im, pad_ratio=0.06), bg_remover


def _export_textured_obj_to_target(obj_path: Path, out_path: Path, blender_bin: str | None) -> None:
    ext = out_path.suffix.lower()
    if ext == ".obj":
        shutil.copy2(obj_path, out_path)
        for suffix in (".mtl", ".png", ".jpg", "_metallic.png", "_metallic.jpg", "_roughness.png", "_roughness.jpg", "_normal.png", "_normal.jpg"):
            sidecar = obj_path.with_name(obj_path.stem + suffix)
            if sidecar.is_file():
                shutil.copy2(sidecar, out_path.with_name(out_path.stem + suffix))
        return

    if blender_bin:
        proc = subprocess.run(
            [
                blender_bin,
                "-b",
                "--factory-startup",
                "--python-expr",
                _BLENDER_CONVERT_EXPR,
                "--",
                str(obj_path),
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and out_path.is_file():
            return
        err = (proc.stderr or proc.stdout or "").strip()[-300:]
        print(f"[warn] blender glb conversion failed ({err}); falling back to trimesh", file=sys.stderr)

    import numpy as np
    import trimesh

    loaded = trimesh.load(str(obj_path), process=False)
    try:
        geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
        if geoms and loaded.bounds is not None:
            bmin, bmax = loaded.bounds
            shift = np.array([-(bmin[0] + bmax[0]) * 0.5, -bmin[1], -(bmin[2] + bmax[2]) * 0.5], dtype=float)
            loaded.apply_translation(shift)
        for g in geoms:
            mat = getattr(getattr(g, "visual", None), "material", None)
            if mat is not None and hasattr(mat, "to_pbr"):
                pbr = mat.to_pbr()
                if getattr(pbr, "roughnessFactor", None) is None:
                    pbr.roughnessFactor = 0.68
                if getattr(pbr, "metallicFactor", None) is None:
                    pbr.metallicFactor = 0.05
                g.visual.material = pbr
    except Exception:
        pass
    loaded.export(str(out_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hunyuan3D-2.1 headless 3D mesh generator")
    parser.add_argument("--image", required=True, help="Primary input concept image path (front view)")
    parser.add_argument("--refs-dir", default="", help="Optional directory of extra multi-angle reference images")
    parser.add_argument("--ref-images", nargs="+", default=[], help="Optional extra reference image paths for multiview paint")
    parser.add_argument("--out", required=True, help="Output 3D file path (.glb/.gltf/.obj/.stl)")
    parser.add_argument("--prompt", default="", help="Optional prompt metadata (unused by shape model)")
    parser.add_argument("--repo-dir", default="", help="Path to Hunyuan3D-2.1 checkout")
    parser.add_argument("--steps", type=int, default=32, help="Shape diffusion steps (default: 32)")
    parser.add_argument("--octree-res", type=int, default=416, help="Shape octree marching-cubes resolution (default: 416)")
    parser.add_argument("--num-chunks", type=int, default=12000, help="SDF query batch size for VRAM safety (default: 12000)")
    parser.add_argument("--guidance", type=float, default=5.5, help="Image conditioning guidance scale (default: 5.5)")
    parser.add_argument("--views", type=int, default=6, help="Paint multiview count (default: 6)")
    parser.add_argument("--res", type=int, default=512, help="Paint multiview resolution (default: 512)")
    parser.add_argument("--seed", type=int, default=42, help="Generation RNG seed (default: 42)")
    parser.add_argument("--no-texture", action="store_true", help="Export geometry only (skip PBR paint stage)")
    parser.add_argument("--mesh", default="", help="Optional existing base mesh (.obj/.glb) to paint directly (skips hy3dshape)")
    parser.add_argument("--keep-uv", action="store_true", help="Preserve existing UV layout on --mesh instead of running xatlas")
    parser.add_argument("--save-maps-dir", default="", help="Optional directory to save calibrated albedo/metallic/roughness PNG maps")
    parser.add_argument("--no-remesh", action="store_true", help="Skip quadric decimation before UV unwrapping")
    parser.add_argument("--face-focus", action="store_true", help="Run zoomed close-up head/face PBR paint pass + ROI UV/mesh protection")
    parser.add_argument("--hand-focus", action="store_true", help="Run zoomed close-up left/right hand PBR paint passes for outstretched arms")
    parser.add_argument("--no-roi-uv", action="store_true", help="Disable head/hand UV texel density boost")
    parser.add_argument("--faces", type=int, default=50000, help="Target face count when remeshing (default: 50000)")
    args = parser.parse_args(argv)

    img_path = Path(args.image).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    if not img_path.is_file():
        print(f"error: input image not found: {img_path}", file=sys.stderr)
        return 2

    repo_dir = _resolve_repo_dir(args.repo_dir)
    if not (repo_dir / "hy3dshape").is_dir():
        print(f"error: Hunyuan3D repo not found at {repo_dir} (set GIN_HUNYUAN3D_DIR)", file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for extra_path in (
        repo_dir,
        repo_dir / "hy3dshape",
        repo_dir / "hy3dpaint",
        repo_dir / "hy3dpaint" / "custom_rasterizer",
    ):
        s = str(extra_path)
        if s not in sys.path:
            sys.path.insert(0, s)

    _apply_hf_privacy_guard()
    import torch
    from PIL import Image

    _install_runtime_shims()
    os.chdir(repo_dir)

    t0 = time.monotonic()
    bg_remover = None
    ref_paths = _discover_reference_images(
        img_path,
        refs_dir=str(args.refs_dir or ""),
        ref_images=list(args.ref_images or []),
        max_refs=4,
    )
    im, bg_remover = _load_segmented_reference(ref_paths[0], bg_remover=bg_remover)
    extra_ref_ims = []
    for rp in ref_paths[1:]:
        ex_im, bg_remover = _load_segmented_reference(rp, bg_remover=bg_remover)
        extra_ref_ims.append(ex_im)
    if extra_ref_ims:
        print(f"[hy3d] loaded {1 + len(extra_ref_ims)} reference views for PBR paint")

    existing_mesh_path = Path(args.mesh).expanduser().resolve() if str(args.mesh or "").strip() else None
    if existing_mesh_path is not None:
        if not existing_mesh_path.is_file():
            print(f"error: base mesh not found: {existing_mesh_path}", file=sys.stderr)
            return 2
        mesh = None
        t1 = time.monotonic()
        print(f"[hy3d] using existing base mesh {existing_mesh_path} (skipping shape diffusion)")
    else:
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        octree_res = max(256, min(512, int(args.octree_res)))
        num_chunks = max(4000, min(50000, int(args.num_chunks)))
        mesh = shape_pipe(
            image=im,
            num_inference_steps=max(5, int(args.steps)),
            guidance_scale=max(1.0, float(args.guidance)),
            octree_resolution=octree_res,
            num_chunks=num_chunks,
            generator=generator,
        )[0]
        t1 = time.monotonic()
        print(f"[hy3d] shape generated in {t1 - t0:.1f}s ({len(mesh.vertices)} verts, {len(mesh.faces)} faces)")

        if args.no_texture or out_path.suffix.lower() == ".stl":
            mesh.export(str(out_path))
            print(f"[hy3d] saved geometry -> {out_path} ({out_path.stat().st_size}B)")
            return 0

        del shape_pipe
        gc.collect()
        torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="hy3d_paint_") as tmpdir:
        tmp_dir = Path(tmpdir)
        white_obj = tmp_dir / "white_mesh.obj"
        painted_obj = tmp_dir / "textured_mesh.obj"
        ref_png = tmp_dir / "rembg_ref.png"
        im.save(ref_png)
        paint_refs: list[Path] = [ref_png]
        for r_idx, ex_im in enumerate(extra_ref_ims, start=1):
            ex_p = tmp_dir / f"rembg_ref_{r_idx}.png"
            ex_im.save(ex_p)
            paint_refs.append(ex_p)
        if existing_mesh_path is not None:
            if existing_mesh_path.suffix.lower() == ".obj":
                shutil.copy2(existing_mesh_path, white_obj)
            else:
                import trimesh

                trimesh.load(str(existing_mesh_path), force="mesh", process=False).export(str(white_obj))
        else:
            mesh.export(str(white_obj))
            del mesh

        import torchvision_fix  # noqa: F401
        import hy3dpaint.textureGenPipeline as tgp
        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        roi_enabled = bool(args.face_focus or args.hand_focus)
        tgp.remesh_mesh = lambda mp, rp: _decimate_mesh_obj(
            mp, rp, target_count=max(2000, int(args.faces)), roi_focus=roi_enabled
        )

        cfg = Hunyuan3DPaintConfig(max_num_view=max(1, int(args.views)), resolution=max(256, int(args.res)))
        cfg.multiview_cfg_path = str(repo_dir / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
        cfg.realesrgan_ckpt_path = str(repo_dir / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
        paint_pipe = Hunyuan3DPaintPipeline(cfg)
        _offload_unused_paint_models(paint_pipe)
        use_keep_uv = bool(args.keep_uv)
        paint_kwargs: dict[str, object] = {
            "mesh_path": str(white_obj),
            "image_path": [str(p) for p in paint_refs] if len(paint_refs) > 1 else str(ref_png),
            "output_mesh_path": str(painted_obj),
            "use_remesh": False if (bool(args.no_remesh) or use_keep_uv) else True,
            "save_glb": False,
        }
        if args.face_focus:
            paint_kwargs["face_focus"] = True
        if args.hand_focus:
            paint_kwargs["hand_focus"] = True
        if roi_enabled and not bool(args.no_roi_uv) and not use_keep_uv:
            paint_kwargs["roi_uv_boost"] = True
        if use_keep_uv:
            paint_kwargs["keep_uv"] = True
        paint_pipe(**paint_kwargs)
        del paint_pipe
        gc.collect()
        torch.cuda.empty_cache()

        t2 = time.monotonic()
        print(f"[hy3d] pbr texture painted in {t2 - t1:.1f}s")
        _calibrate_pbr_maps(painted_obj)
        maps_dir_raw = str(args.save_maps_dir or "").strip()
        if maps_dir_raw:
            maps_dir = Path(os.path.expanduser(maps_dir_raw)).resolve()
            maps_dir.mkdir(parents=True, exist_ok=True)
            for suffix, dst_name in (
                (".png", "albedo.png"),
                (".jpg", "albedo.jpg"),
                ("_metallic.png", "metallic.png"),
                ("_metallic.jpg", "metallic.jpg"),
                ("_roughness.png", "roughness.png"),
                ("_roughness.jpg", "roughness.jpg"),
                ("_normal.png", "normal.png"),
                ("_normal.jpg", "normal.jpg"),
            ):
                src_m = painted_obj.with_name(painted_obj.stem + suffix)
                if src_m.is_file():
                    shutil.copy2(src_m, maps_dir / dst_name)
        _export_textured_obj_to_target(painted_obj, out_path, shutil.which("blender"))

    if not out_path.is_file():
        print(f"error: failed to write {out_path}", file=sys.stderr)
        return 1
    print(f"[hy3d] exported {out_path} ({out_path.stat().st_size}B) in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
