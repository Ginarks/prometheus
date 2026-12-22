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


def _decimate_mesh_obj(mesh_path: str, remesh_path: str, target_count: int = 40000) -> None:
    """Clean & decimate high-res Marching Cubes mesh safely across trimesh 4.x / 5.x."""
    import numpy as np
    import pymeshlab
    import trimesh

    ms = pymeshlab.MeshSet()
    if str(mesh_path).endswith(".glb"):
        ms.load_new_mesh(str(mesh_path), load_in_a_single_layer=True)
    else:
        ms.load_new_mesh(str(mesh_path))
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
    """Keep heavy encoders off GPU when idle (~2.5+ GiB VRAM saved for multiview UNet denoising)."""
    import torch

    mv = getattr(paint_pipe, "models", {}).get("multiview_model")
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

    mod.to("cpu")
    orig_forward = mod.forward

    def _cpu_offloaded_forward(*args, **kwargs):
        mod.to(target_device)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            mod.to("cpu")
            torch.cuda.empty_cache()

    mod.forward = _cpu_offloaded_forward


_BLENDER_CONVERT_EXPR = """
import sys, bpy
src, dst = sys.argv[-2], sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=src)
bpy.ops.object.select_all(action='DESELECT')
for ob in bpy.context.scene.objects:
    if ob.type == 'MESH':
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
bpy.ops.object.shade_smooth()
for mat in bpy.data.materials:
    if mat.use_nodes and mat.node_tree:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            if 'Specular IOR Level' in bsdf.inputs:
                inp = bsdf.inputs['Specular IOR Level']
                if not inp.is_linked and inp.default_value > 0.42:
                    inp.default_value = 0.42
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


def _export_textured_obj_to_target(obj_path: Path, out_path: Path, blender_bin: str | None) -> None:
    ext = out_path.suffix.lower()
    if ext == ".obj":
        shutil.copy2(obj_path, out_path)
        for suffix in (".mtl", ".png", "_metallic.png", "_roughness.png", "_normal.png"):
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

    import trimesh

    loaded = trimesh.load(str(obj_path), process=False)
    loaded.export(str(out_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hunyuan3D-2.1 headless 3D mesh generator")
    parser.add_argument("--image", required=True, help="Input concept image path")
    parser.add_argument("--out", required=True, help="Output 3D file path (.glb/.gltf/.obj/.stl)")
    parser.add_argument("--prompt", default="", help="Optional prompt metadata (unused by shape model)")
    parser.add_argument("--repo-dir", default="", help="Path to Hunyuan3D-2.1 checkout")
    parser.add_argument("--steps", type=int, default=30, help="Shape diffusion steps (default: 30)")
    parser.add_argument("--views", type=int, default=6, help="Paint multiview count (default: 6)")
    parser.add_argument("--res", type=int, default=512, help="Paint multiview resolution (default: 512)")
    parser.add_argument("--seed", type=int, default=42, help="Generation RNG seed (default: 42)")
    parser.add_argument("--no-texture", action="store_true", help="Export geometry only (skip PBR paint stage)")
    parser.add_argument("--no-remesh", action="store_true", help="Skip quadric decimation before UV unwrapping")
    parser.add_argument("--faces", type=int, default=40000, help="Target face count when remeshing (default: 40000)")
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
    im = Image.open(img_path)
    if im.mode != "RGBA":
        from hy3dshape.rembg import BackgroundRemover

        im = BackgroundRemover()(im)

    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    mesh = shape_pipe(
        image=im,
        num_inference_steps=max(5, int(args.steps)),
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
        mesh.export(str(white_obj))
        del mesh

        import torchvision_fix  # noqa: F401
        import hy3dpaint.textureGenPipeline as tgp
        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        tgp.remesh_mesh = lambda mp, rp: _decimate_mesh_obj(mp, rp, target_count=max(2000, int(args.faces)))

        cfg = Hunyuan3DPaintConfig(max_num_view=max(1, int(args.views)), resolution=max(256, int(args.res)))
        cfg.multiview_cfg_path = str(repo_dir / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
        cfg.realesrgan_ckpt_path = str(repo_dir / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
        paint_pipe = Hunyuan3DPaintPipeline(cfg)
        _offload_unused_paint_models(paint_pipe)
        paint_pipe(
            mesh_path=str(white_obj),
            image_path=str(ref_png),
            output_mesh_path=str(painted_obj),
            use_remesh=not bool(args.no_remesh),
            save_glb=False,
        )
        del paint_pipe
        gc.collect()
        torch.cuda.empty_cache()

        t2 = time.monotonic()
        print(f"[hy3d] pbr texture painted in {t2 - t1:.1f}s")
        _export_textured_obj_to_target(painted_obj, out_path, shutil.which("blender"))

    if not out_path.is_file():
        print(f"error: failed to write {out_path}", file=sys.stderr)
        return 1
    print(f"[hy3d] exported {out_path} ({out_path.stat().st_size}B) in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
