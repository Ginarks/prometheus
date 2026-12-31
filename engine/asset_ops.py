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
from engine.asset_blender_scripts import (
    _BLENDER_ANIM_GLB_SCRIPT,
    _BLENDER_ASSEMBLE_SCRIPT,
    _BLENDER_PREVIEW_SCRIPT,
    _BLENDER_PROCEDURAL_SCRIPT,
    _parse_assemble_part_token,
)
from engine.asset_helpers import (
    _HUMANOID_RE,
    _bbox_is_sane,
    _clean_isolated_alpha_components,
    _crop_extremity_ref,
    _crop_upper_bust_ref,
    _extract_foreground_bbox,
    _format_2d_prompt,
    _format_concept_prompt,
    _parse_asset_spec,
    _render_cmd_argv,
    _resolve_refs_dir_images,
    _score_humanoid_pose_image,
    _to_relative_bbox,
    is_humanoid_prompt,
)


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
    seed: int | None = None,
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
        if seed is not None and "sd-cli" in Path(argv[0]).name.lower() and "--seed" not in argv and "-s" not in argv:
            argv.extend(["--seed", str(int(seed))])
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
    """Generate/edit/layerize a 2D image via local sd-cli/ComfyUI or VPN-guarded NanoGPT Image API."""
    from engine.remote import (
        DEFAULT_REMOTE_LAYERIZE_MODEL,
        DEFAULT_REMOTE_RMBG_MODEL,
        DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,
        _is_policy_or_region_block,
        normalize_online_mode,
        normalize_require_vpn,
        remote_edit_image,
    )

    raw_arg = (arg or "").strip()
    low_raw = raw_arg.lower()
    eff_online = normalize_online_mode(
        online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
    )
    eff_vpn = normalize_require_vpn(
        require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
    )

    if low_raw.startswith("edit ") or low_raw.startswith("edit:"):
        rest_e = raw_arg[4:].lstrip(":").strip()
        segs = [s.strip() for s in rest_e.split("|") if s.strip()]
        if len(segs) < 2:
            return "error: usage: gen_img edit <src.png> | <instruction> [| out.png] [| model:<slug>]"
        src_path = resolve_cwd_path(segs[0], cwd)
        edit_prompt = segs[1]
        out_raw = ""
        model_slug = ""
        for ex in segs[2:]:
            if ex.lower().startswith("model:"):
                model_slug = ex.split(":", 1)[1].strip()
            elif not out_raw:
                out_raw = ex
        out_path = resolve_cwd_path(out_raw or f"{src_path.stem}_edit.png", cwd)
        if eff_online == "offline":
            return "error: /img edit requires `/online auto` or `/online remote` (NanoGPT image-edit API)"
        _notify(on_progress, "editing remote")
        ok_e, msg_e = remote_edit_image(
            prompt=edit_prompt,
            image_path=src_path,
            out_path=out_path,
            model_override=model_slug,
            fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
            require_vpn=eff_vpn,
        )
        if not ok_e:
            return f"error: {msg_e}"
        return f"[img] generated {out_path} {msg_e} ({out_path.stat().st_size}B) — inspect with [tool] see {out_path}"

    if low_raw.startswith("rmbg ") or low_raw.startswith("rmbg:"):
        rest_r = raw_arg[4:].lstrip(":").strip()
        segs = [s.strip() for s in rest_r.split("|") if s.strip()]
        if not segs:
            return "error: usage: gen_img rmbg <src.png> [| out.png] [| model:<slug>]"
        src_path = resolve_cwd_path(segs[0], cwd)
        out_raw = ""
        model_slug = ""
        for ex in segs[1:]:
            if ex.lower().startswith("model:"):
                model_slug = ex.split(":", 1)[1].strip()
            elif not out_raw:
                out_raw = ex
        out_path = resolve_cwd_path(out_raw or f"{src_path.stem}_nobg.png", cwd)
        if eff_online == "offline":
            return "error: /img rmbg requires `/online auto` or `/online remote` (NanoGPT image API)"
        _notify(on_progress, "removing bg")
        ok_r, msg_r = remote_edit_image(
            prompt="",
            image_path=src_path,
            out_path=out_path,
            model_override=model_slug,
            default_model=DEFAULT_REMOTE_RMBG_MODEL,
            resolution="auto",
            n=1,
            fallback_models=("birefnet/v2",),
            require_vpn=eff_vpn,
        )
        return (
            f"[img] generated {out_path} {msg_r} ({out_path.stat().st_size}B) — inspect with [tool] see {out_path}"
            if ok_r
            else f"error: {msg_r}"
        )

    if low_raw.startswith("layerize ") or low_raw.startswith("layerize:"):
        rest_l = raw_arg[8:].lstrip(":").strip()
        segs = [s.strip() for s in rest_l.split("|") if s.strip()]
        if not segs:
            return "error: usage: gen_img layerize <src.png> [| out_dir] [| parts:head,hair,body,...] [| model:<slug>]"
        src_path = resolve_cwd_path(segs[0], cwd)
        out_dir_raw = ""
        model_slug = ""
        parts_list: list[str] = []
        extra_prompt = "Separate into base character body and isolated foreground layers"
        for ex in segs[1:]:
            low_ex = ex.lower()
            if low_ex.startswith("model:"):
                model_slug = ex.split(":", 1)[1].strip()
            elif low_ex.startswith("parts:"):
                parts_list = [p.strip() for p in ex.split(":", 1)[1].split(",") if p.strip()]
            elif not out_dir_raw and ("/" in ex or "\\" in ex or " " not in ex):
                out_dir_raw = ex
            else:
                extra_prompt = ex
        out_dir = resolve_cwd_path(out_dir_raw or f"{src_path.stem}_layers", cwd)
        if eff_online == "offline":
            return "error: /img layerize requires `/online auto` or `/online remote` (NanoGPT layerize API)"

        if not parts_list:
            _notify(on_progress, "layerizing")
            ok_l, msg_l = remote_edit_image(
                prompt=extra_prompt,
                image_path=src_path,
                out_path=out_dir / "layer_00.png",
                out_dir=out_dir,
                model_override=model_slug,
                default_model=DEFAULT_REMOTE_LAYERIZE_MODEL,
                resolution="auto",
                n=1,
                require_vpn=eff_vpn,
            )
            if ok_l:
                return f"[img] layerized {src_path} {msg_l}"
            if model_slug or not _is_policy_or_region_block(msg_l):
                return f"error: {msg_l}"
            parts_list = ["full cutout", "head bust", "hair", "headless body"]

        out_dir.mkdir(parents=True, exist_ok=True)
        saved_layers: list[Path] = []
        used_models: list[str] = []
        last_part_err = ""
        for idx, part_name in enumerate(parts_list):
            slug = re.sub(r"[^a-z0-9]+", "_", part_name.lower()).strip("_") or f"part_{idx}"
            target_p = out_dir / f"layer_{idx:02d}_{slug}.png"
            _notify(on_progress, f"layer:{slug}")
            if slug in ("full", "full_cutout", "cutout", "base"):
                ok_p, msg_p = remote_edit_image(
                    prompt="",
                    image_path=src_path,
                    out_path=target_p,
                    model_override=model_slug,
                    default_model=DEFAULT_REMOTE_RMBG_MODEL,
                    resolution="auto",
                    n=1,
                    fallback_models=("bria/remove-background-guided", "birefnet/v2", DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL),
                    require_vpn=eff_vpn,
                )
            elif slug in ("head_bust", "head_clean", "bust"):
                ok_p, msg_p = remote_edit_image(
                    prompt=(
                        "Isolate ONLY the head, face, hair, and a solid straight vertical neck cylinder cleanly on a plain solid light gray "
                        "background with flat shadowless lighting; cleanly remove all shoulders, collarbones, chest, arms, and torso "
                        "below mid-neck, keeping hair tucked cleanly behind/beside the shoulders rather than hanging over the chest"
                    ),
                    image_path=src_path,
                    out_path=target_p,
                    model_override=model_slug,
                    fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                    require_vpn=eff_vpn,
                )
                if ok_p:
                    _clean_isolated_alpha_components(target_p, keep_largest_only=True)
            elif slug in ("headless_body", "body_only", "torso_only"):
                ok_p, msg_p = remote_edit_image(
                    prompt=(
                        "Keep the exact same body, arms, hands, legs, skin/outfit, and standing pose from this "
                        "reference; cleanly remove ONLY the head, face, and hair above upper-neck leaving the full "
                        "vertical neck stump capped cleanly just below the jawline on a plain solid light gray background with flat shadowless lighting"
                    ),
                    image_path=src_path,
                    out_path=target_p,
                    model_override=model_slug,
                    fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                    require_vpn=eff_vpn,
                )
                if ok_p:
                    _clean_isolated_alpha_components(target_p, keep_largest_only=True)
            else:
                ok_p, msg_p = remote_edit_image(
                    prompt=part_name,
                    image_path=src_path,
                    out_path=target_p,
                    model_override=model_slug,
                    default_model="meta/sam-3.1/image",
                    resolution="auto",
                    n=1,
                    fallback_models=("bria/remove-background-guided", DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL),
                    require_vpn=eff_vpn,
                )
                if ok_p and any(k in slug for k in ("head", "face", "torso", "body")):
                    _clean_isolated_alpha_components(target_p, keep_largest_only=True)
            if ok_p and target_p.is_file():
                saved_layers.append(target_p)
                used_models.append(msg_p.replace("via remote:", "").strip())
            else:
                last_part_err = msg_p

        if not saved_layers:
            return f"error: {last_part_err or 'layerize extracted no parts'}"
        uniq_models = ",".join(dict.fromkeys(used_models))
        names = ",".join(p.name for p in saved_layers)
        return f"[img] layerized {src_path} via remote:{uniq_models} ({len(saved_layers)} layers -> {out_dir}: {names})"

    prompt, out_path, opts = _parse_asset_spec(raw_arg, default_ext=".png", default_prefix="img", cwd=cwd)
    if not prompt:
        return "error: usage: gen_img <prompt> | <out.png> [| WxH] [| tile|skybox|sprite]"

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


def native_assemble_glb(
    arg: str,
    *,
    cwd: str | None = None,
    on_progress: Callable[[str], None] | None = None,
    stitch: bool | None = None,
    base_bbox: list[float] | None = None,
) -> str:
    """Assemble modular .glb meshes onto semantic sockets (with optional watertight stitch + bake)."""
    import json

    segs = [s.strip() for s in (arg or "").split("|") if s.strip()]
    if len(segs) < 2:
        return (
            "error: usage: assemble_glb <base.glb> | [out.glb |] <socket>:<part.glb>[@scale][@dx,dy,dz] "
            "[| stitch] [| anim:<preset>]"
        )
    base_path = resolve_cwd_path(segs[0], cwd)
    if not base_path.is_file():
        return f"error: base mesh not found: {base_path}"

    idx = 1
    second = segs[1]
    if ":" not in second and Path(second).suffix.lower() in (".glb", ".gltf"):
        out_path = resolve_cwd_path(second, cwd)
        idx = 2
    else:
        out_path = _default_asset_path("glb", prefix="assembled")

    parts_cfg: list[dict[str, Any]] = []
    anim_preset = ""
    preview_arg = ""
    stitch_flag = bool(stitch) if stitch is not None else False
    eff_base_bbox = list(base_bbox) if base_bbox is not None else None
    for tok in segs[idx:]:
        low_tok = tok.lower()
        if low_tok in ("stitch", "unify", "merge"):
            stitch_flag = True
            continue
        if low_tok in ("no-stitch", "nostitch", "keep-parts"):
            stitch_flag = False
            continue
        if low_tok.startswith("base_bbox:"):
            coords = [c.strip() for c in tok.split(":", 1)[1].split(",")]
            if len(coords) != 5:
                return f"error: assemble_glb: invalid base_bbox in '{tok}'"
            try:
                eff_base_bbox = [float(c) for c in coords]
            except ValueError:
                return f"error: assemble_glb: non-numeric base_bbox in '{tok}'"
            continue
        if low_tok.startswith("anim:"):
            anim_preset = tok.split(":", 1)[1].strip()
            continue
        if low_tok.startswith("preview:"):
            preview_arg = tok.split(":", 1)[1].strip()
            continue
        spec, err = _parse_assemble_part_token(tok, cwd=cwd)
        if spec is None:
            return f"error: assemble_glb: {err}"
        parts_cfg.append(spec)

    if not parts_cfg:
        return "error: assemble_glb requires at least one <socket>:<part.glb> attachment"

    blender_bin = shutil.which("blender")
    if not blender_bin:
        return "error: blender binary not found on PATH for assemble_glb"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path = resolve_cwd_path(preview_arg, cwd) if preview_arg else out_path.with_suffix(".preview.png")
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    use_dict_payload = stitch_flag or eff_base_bbox is not None or any("bbox" in p for p in parts_cfg)
    payload_obj: Any = (
        {
            "parts": parts_cfg,
            "base_bbox": eff_base_bbox,
            "stitch": stitch_flag,
            "target_height": 1.800,
        }
        if use_dict_payload
        else parts_cfg
    )

    tmp_script: Path | None = None
    _notify(on_progress, f"{'stitch' if stitch_flag else 'assemble'}:{len(parts_cfg)} parts")
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_asm_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_ASSEMBLE_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--python", str(tmp_script), "--", str(base_path), str(out_path), json.dumps(payload_obj)],
            capture_output=True,
            text=True,
            timeout=180 if stitch_flag else 120,
        )
    except Exception as exc:
        return f"error: assemble_glb failed: {exc}"
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-260:]
        return f"error: assemble_glb failed: {err}"

    anim_note = ""
    if anim_preset and out_path.suffix.lower() in (".glb", ".gltf"):
        _notify(on_progress, f"anim:{anim_preset}")
        a_ok, a_info = _apply_glb_animation(blender_bin, out_path, out_path, preset=anim_preset)
        if a_ok:
            anim_note = f" | anim={a_info}"

    _notify(on_progress, "preview")
    _render_mesh_preview(blender_bin, out_path, preview_path)
    prev_txt = f" | preview={preview_path} (inspect with [tool] see {preview_path})" if preview_path.is_file() else ""
    sockets_txt = ",".join(p["socket"] for p in parts_cfg)
    stitch_note = " | stitched" if stitch_flag else ""
    bbox_note = " | bbox=on" if eff_base_bbox is not None else ""
    return f"[3d] assembled {out_path} ({out_path.stat().st_size}B | sockets={sockets_txt}{stitch_note}{bbox_note}){anim_note}{prev_txt}"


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


def _generate_pose_checked_concept(
    *,
    prompt: str,
    out_path: Path,
    width: int,
    height: int,
    pose: str = "",
    view: str = "",
    online_mode: str | None = None,
    require_vpn: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Generate a concept image, rerolling seeds when humanoid T/A-pose silhouette checks fail."""
    clean_p = (prompt or "").strip()
    is_char = is_humanoid_prompt(clean_p) or pose in ("a", "t", "a-pose", "t-pose")
    is_front_pose = is_char and (view.strip().lower() in ("", "front")) and not any(
        v in clean_p.lower() for v in ("three-quarter", "3/4", "bust", "portrait", "headshot")
    )
    eff_pose = pose or ("t" if ("t-pose" in clean_p.lower() or "t pose" in clean_p.lower()) else "a")
    try:
        max_tries = max(1, min(4, int(os.environ.get("GIN_3D_POSE_RETRIES", "3") or 3)))
    except ValueError:
        max_tries = 3
    if not is_front_pose:
        max_tries = 1

    eff_prompt = _format_concept_prompt(clean_p, pose=pose, view=view)
    best_score = -999.0
    best_bytes: bytes | None = None
    last_msg = ""

    for attempt in range(max_tries):
        seed_val = None if attempt == 0 else random.randint(100, 9999999)
        ok_img, msg_img = _run_2d_generation(
            prompt=eff_prompt,
            out_path=out_path,
            width=width,
            height=height,
            online_mode=online_mode,
            require_vpn=require_vpn,
            seed=seed_val,
        )
        last_msg = msg_img
        if not ok_img or not out_path.is_file():
            if best_bytes is not None:
                out_path.write_bytes(best_bytes)
                return True, f"{out_path} (best pose kept)"
            return False, msg_img
        if max_tries == 1:
            return True, msg_img
        pose_ok, sc, _why = _score_humanoid_pose_image(out_path, pose=eff_pose)
        if pose_ok:
            return True, msg_img
        if sc > best_score:
            best_score = sc
            try:
                best_bytes = out_path.read_bytes()
            except OSError:
                pass
        if attempt + 1 < max_tries:
            _notify(on_progress, f"pose reroll {attempt + 2}/{max_tries}")

    if best_bytes is not None:
        out_path.write_bytes(best_bytes)
    return True, last_msg


def inspect_glb_materials(glb_path: Path) -> dict[str, Any]:
    """Pure-stdlib glTF 2.0 material/texture/geometry presence check (never crashes)."""
    import struct as _struct

    try:
        raw = glb_path.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            return {"ok": False, "error": "not a valid GLB header"}
        jlen = _struct.unpack_from("<I", raw, 12)[0]
        j = json.loads(raw[20 : 20 + jlen].decode("utf-8", errors="replace"))
        meshes = len(j.get("meshes") or [])
        mats = len(j.get("materials") or [])
        texs = len(j.get("textures") or [])
        imgs = len(j.get("images") or [])
        skins = len(j.get("skins") or [])
        joints = len(((j.get("skins") or [{}])[0] or {}).get("joints") or []) if skins else 0
        anims = len(j.get("animations") or [])
        morphs = 0
        for m in j.get("meshes") or []:
            for pr in m.get("primitives") or []:
                morphs = max(morphs, len(pr.get("targets") or []))
        untextured = mats == 0 or (texs == 0 and imgs == 0)
        return {
            "ok": True,
            "meshes": meshes,
            "materials": mats,
            "textures": texs,
            "images": imgs,
            "joints": joints,
            "morphs": morphs,
            "animations": anims,
            "untextured": untextured,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _inspect_paint_maps(maps_dir: Path) -> tuple[bool, str]:
    """Reject missing or blank (<=4x4 / flat placeholder) Hunyuan paint maps."""
    if not maps_dir.is_dir():
        return False, "maps directory not created"
    files = [
        p for p in sorted(maps_dir.iterdir())
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".tga")
    ]
    if not files:
        return False, "no image maps produced in maps/"
    try:
        from PIL import Image as _PILImage

        for fp in files:
            with _PILImage.open(fp) as im:
                w, h = im.size
                if w <= 4 or h <= 4:
                    return False, f"blank placeholder map {fp.name} ({w}x{h}px)"
                if "albedo" in fp.name.lower() or "base" in fp.name.lower() or "color" in fp.name.lower() or len(files) == 1:
                    small = im.convert("RGB").resize((16, 16))
                    px = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
                    spread = max(max(c[i] for c in px) - min(c[i] for c in px) for i in range(3))
                    if spread < 3:
                        return False, f"flat single-color map {fp.name} ({w}x{h}px, spread={spread})"
    except Exception:
        pass
    return True, f"{len(files)} map(s) OK"


def _format_paint_failure(
    *,
    returncode: int,
    stdout: str,
    stderr: str,
    log_path: Path,
    why: str,
    vram_note: str,
    out_path: Path,
) -> str:
    """Format an actionable paint failure message with combined stdout+stderr, signal & fallbacks."""
    import signal as _signal

    combined = ((stdout or "") + ("\n" if stdout and stderr else "") + (stderr or "")).strip()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined + "\n", encoding="utf-8", errors="replace")
    except Exception:
        pass
    sig_txt = ""
    if returncode < 0:
        try:
            sig_txt = f" ({_signal.Signals(-returncode).name})"
        except Exception:
            sig_txt = f" (signal {-returncode})"
    tail_lines = [ln for ln in combined.splitlines() if ln.strip()][-24:]
    tail = "\n".join(tail_lines)[-1800:] if tail_lines else f"exit {returncode}{sig_txt}"
    low_comb = combined.lower()
    hints: list[str] = []
    if any(k in low_comb for k in ("memory access fault", "page not present", "hip error", "rocm", "out of memory", "cuda out of memory")):
        hints.append("ROCm/GPU fault detected during high-mem multiview paint.")
    elif returncode == -11:
        hints.append("Paint process segfaulted (SIGSEGV).")
    hints.append("Retry lower-mem draft paint: add `draft` (uses 6 views, no hand-focus).")
    hints.append(
        f"Or use reliable local GPU-free fallback tool: `[tool] penta_char female | {out_path} | mode=regions,rig=1` "
        "(NOTE: invoke as a `[tool]` verb, NOT a shell command)."
    )
    hint_block = "\n".join(f"  - {h}" for h in hints)
    return (
        f"error: human paint stage failed ({why}; exit={returncode}{sig_txt}; log={log_path}){vram_note}\n"
        f"--- hints ---\n{hint_block}\n"
        f"--- combined output tail ---\n{tail}"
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
    low_raw = (arg or "").strip().lower()
    if low_raw in ("setup-human", "setup_human", "install-mpfb", "setup-mpfb"):
        from engine.character_base import install_mpfb_extension

        _notify(on_progress, "installing MPFB2")
        ok_inst, msg_inst = install_mpfb_extension(shutil.which("blender"))
        return f"[3d] {msg_inst}" if ok_inst else f"error: {msg_inst}"
    if low_raw == "assemble" or low_raw.startswith("assemble "):
        return native_assemble_glb((arg or "").strip()[8:].strip(), cwd=cwd, on_progress=on_progress)
    if low_raw == "graft" or low_raw.startswith("graft "):
        from engine.mesh_graft import native_graft_glb

        return native_graft_glb((arg or "").strip()[5:].strip(), cwd=cwd, on_progress=on_progress)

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
        if use_ai_3d and opts.get("preset") == "human":
            from engine.character_base import build_mpfb_base, detect_concept_pose, finalize_rigged_character, mpfb_is_available
            from engine.remote import (
                DEFAULT_REMOTE_RMBG_MODEL,
                DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,
                normalize_online_mode,
                normalize_require_vpn,
                remote_edit_image,
            )

            if not blender_bin or not mpfb_is_available(blender_bin):
                return (
                    "error: `human` preset requires Blender + MPFB2 extension; "
                    f"run `/3d setup-human` once to install it automatically{vram_note}"
                )

            human_dir = out_path.with_name(f"{out_path.stem}_human")
            human_dir.mkdir(parents=True, exist_ok=True)
            base_blend = human_dir / "base.blend"
            paint_obj = human_dir / "base_paint.obj"
            maps_dir = human_dir / "maps"
            painted_tmp_glb = human_dir / "painted_body.glb"

            # 1) Prepare front concept reference image (per-stage resume if valid!)
            ref_img_str = opts["image"]
            concept_note = ""
            reused_stages: list[str] = []
            force_regen = bool(opts.get("force") or opts.get("regen"))
            if ref_img_str:
                src_ref = resolve_cwd_path(ref_img_str, cwd)
                if not src_ref.is_file():
                    return f"error: reference image not found: {src_ref}{vram_note}"
                ref_img_str = str(src_ref)
            else:
                concept_path = human_dir / "00_concept.png"
                if concept_path.is_file() and concept_path.stat().st_size >= 4096 and not force_regen:
                    ref_img_str = str(concept_path)
                    reused_stages.append("concept")
                    concept_note = f" | concept={concept_path} (reused)"
                else:
                    img_size = min(1024, max(512, int(opts.get("width") or 1024)))
                    _notify(on_progress, "human:concept")
                    ok_c, msg_c = _generate_pose_checked_concept(
                        prompt=prompt,
                        out_path=concept_path,
                        width=img_size,
                        height=img_size,
                        pose=str(opts.get("pose") or "a"),
                        online_mode=online_mode,
                        require_vpn=require_vpn,
                        on_progress=on_progress,
                    )
                    if not ok_c or not concept_path.is_file():
                        return f"error: human concept image failed ({msg_c}){vram_note}"
                    ref_img_str = str(concept_path)
                    concept_note = f" | concept={concept_path}"

            # 2) Build clean all-quad 53-bone rigged MPFB2 base mesh (0 GB VRAM, <1s; resume if valid!)
            eff_pose = str(opts.get("pose") or "").strip().lower() or detect_concept_pose(Path(ref_img_str))
            if base_blend.is_file() and paint_obj.is_file() and paint_obj.stat().st_size >= 4096 and not force_regen:
                reused_stages.append("mpfb_base")
            else:
                _notify(on_progress, f"human:mpfb_base({eff_pose}-pose)")
                ok_base, base_info = build_mpfb_base(
                    out_blend=base_blend,
                    out_paint_obj=paint_obj,
                    prompt=prompt,
                    pose=eff_pose,
                    subdivide=0 if opts.get("draft") else 1,
                    rig=bool(opts.get("rig", True)),
                    blender_bin=blender_bin,
                )
                if not ok_base:
                    return f"error: MPFB2 base generation failed: {base_info}{vram_note}"

            # 3) Paint AI PBR textures directly onto MPFB2's anatomical UVMap (skips hy3dshape!)
            _notify(on_progress, "human:paint")
            paint_log = human_dir / "paint_last.log"
            argv = _render_cmd_argv(cmd_tpl, prompt=prompt, out_path=painted_tmp_glb, image=ref_img_str)
            if any("hunyuan3d_cli" in tok for tok in argv):
                argv.extend(
                    [
                        "--mesh",
                        str(paint_obj),
                        "--keep-uv",
                        "--no-remesh",
                        "--save-maps-dir",
                        str(maps_dir),
                        "--views",
                        "6" if opts.get("draft") else "8",
                        "--res",
                        "512",
                    ]
                )
                if not opts.get("draft"):
                    argv.extend(["--face-focus", "--hand-focus"])
                else:
                    argv.append("--face-focus")
            try:
                # 900s: a full 8-view @ 512 bake with face/hand focus measured ~300s
                # of compute + model load on AMD ROCm; 600s was spuriously tight.
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired:
                return (
                    f"error: human paint stage timed out after 900s{vram_note} — "
                    f"retry with `draft` or `[tool] penta_char female | {out_path} | mode=regions,rig=1`"
                )
            except OSError as exc:
                return f"error: failed running GIN_3D_CMD for human paint: {exc}{vram_note}"
            maps_ok, maps_msg = _inspect_paint_maps(maps_dir)
            if not maps_ok or proc.returncode != 0:
                why = maps_msg if not maps_ok else f"nonzero exit {proc.returncode}"
                return _format_paint_failure(
                    returncode=proc.returncode,
                    stdout=proc.stdout or "",
                    stderr=proc.stderr or "",
                    log_path=paint_log,
                    why=why,
                    vram_note=vram_note,
                    out_path=out_path,
                )

            # 4) Optional hair attachment (explicit `hair:<path.glb>` or online SAM hair sculpt when requested)
            hair_path: Path | None = None
            if opts.get("hair"):
                cand_h = resolve_cwd_path(str(opts["hair"]), cwd)
                if cand_h.is_file():
                    hair_path = cand_h
            elif (
                not opts.get("draft")
                and re.search(r"\b(?:hair|blonde|brunette|redhead|braid|ponytail|curls|locks|wavy)\b", low_prompt)
                and not re.search(r"\b(?:bald|shaved|no\s+hair)\b", low_prompt)
            ):
                eff_on_h = normalize_online_mode(
                    online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
                )
                eff_vpn_h = normalize_require_vpn(
                    require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
                )
                if eff_on_h in ("hybrid", "online"):
                    hair_ref = human_dir / "hair_front.png"
                    hair_glb = human_dir / "hair.glb"
                    _notify(on_progress, "human:hair_ref")
                    ok_hr, _ = remote_edit_image(
                        prompt="character hair and hairstyle only without face, neck, or body",
                        image_path=Path(ref_img_str),
                        out_path=hair_ref,
                        default_model="meta/sam-3.1/image",
                        resolution="auto",
                        n=1,
                        fallback_models=("bria/remove-background-guided", DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL),
                        require_vpn=eff_vpn_h,
                    )
                    if ok_hr and hair_ref.is_file():
                        _notify(on_progress, "human:hair_3d")
                        native_gen_3d(
                            f"{prompt} hair only | {hair_glb} | img:{hair_ref} | prop | no-hand-focus",
                            cwd=cwd,
                            server_manager=None,
                            state=None,
                            on_progress=on_progress,
                            online_mode=online_mode,
                            require_vpn=require_vpn,
                        )
                        if hair_glb.is_file():
                            hair_path = hair_glb

            # 5) Re-attach PBR maps + hair onto rigged all-quad MPFB2 .blend and export final .glb
            _notify(on_progress, "human:finalize")
            ok_fin, fin_info = finalize_rigged_character(
                base_blend=base_blend,
                maps_dir=maps_dir,
                out_glb=out_path,
                hair_glb=hair_path,
                blender_bin=blender_bin,
            )
            if not ok_fin:
                return f"error: MPFB2 finalize failed: {fin_info}{vram_note}"

            _notify(on_progress, "preview")
            _render_mesh_preview(blender_bin, out_path, preview_path)
            glb_meta = inspect_glb_materials(out_path)
            mat_note = ""
            if glb_meta.get("ok"):
                mat_note = f" | mats={glb_meta['materials']} tex={glb_meta['textures']} imgs={glb_meta['images']}"
                if glb_meta.get("untextured"):
                    mat_note += " [WARNING: UNTEXTURED]"
            qa_note = ""
            try:
                from gintools.character_qa import audit_character_glb as _audit_glb

                qa_r = _audit_glb(out_path)
                qa_note = f" | qa={qa_r.get('grade', '?')}"
            except Exception:
                pass
            reuse_note = f" | reused={','.join(reused_stages)}" if reused_stages else ""
            prev_txt = (
                f" | preview={preview_path} (inspect with [tool] see {preview_path})"
                if preview_path.is_file()
                else ""
            )
            hair_note = " | +hair" if hair_path is not None else ""
            rig_note = " | rigged(53b)" if opts.get("rig", True) else ""
            return (
                f"[3d] generated {out_path} ({out_path.stat().st_size}B | preset=human{rig_note}{hair_note}{mat_note}{qa_note}{reuse_note})"
                f"{concept_note}{prev_txt} | human_dir={human_dir}{vram_note}"
            )

        if use_ai_3d and bool(opts.get("graft")):
            from engine.mesh_graft import native_graft_glb, normalize_graft_slot
            from engine.remote import (
                DEFAULT_REMOTE_RMBG_MODEL,
                DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,
                normalize_online_mode,
                normalize_require_vpn,
                remote_edit_image,
            )

            if not blender_bin:
                return f"error: 3D graft pipeline requires blender on PATH{vram_note}"

            raw_slots = list(opts.get("graft_slots") or ["head"])
            graft_slots = [s for s in (normalize_graft_slot(x) for x in raw_slots) if s]
            graft_slots = list(dict.fromkeys(graft_slots)) or ["head"]

            graft_dir = out_path.with_name(f"{out_path.stem}_graft")
            graft_dir.mkdir(parents=True, exist_ok=True)
            master_front = graft_dir / "00_master_front.png"
            master_cutout = graft_dir / "00_master_cutout.png"
            img_size = min(1024, max(512, int(opts.get("width") or 1024)))
            eff_online_gr = normalize_online_mode(
                online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
            )
            eff_vpn_gr = normalize_require_vpn(
                require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
            )
            edit_model_gr = str(opts.get("model") or "").strip()
            reuse_refs_gr = bool(opts.get("reuse_refs"))

            ref_img_str = opts["image"]
            if ref_img_str:
                src_front = resolve_cwd_path(ref_img_str, cwd)
                if not src_front.is_file():
                    return f"error: reference image not found: {src_front}{vram_note}"
                shutil.copy2(src_front, master_front)
            else:
                _notify(on_progress, "graft:concept")
                ok_c, msg_c = _generate_pose_checked_concept(
                    prompt=prompt,
                    out_path=master_front,
                    width=img_size,
                    height=img_size,
                    pose=str(opts.get("pose") or ""),
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                    on_progress=on_progress,
                )
                if not ok_c or not master_front.is_file():
                    return f"error: graft concept image failed ({msg_c}){vram_note}"

            if reuse_refs_gr and master_cutout.is_file() and _extract_foreground_bbox(master_cutout) is not None:
                pass
            else:
                shutil.copy2(master_front, master_cutout)
                if eff_online_gr in ("hybrid", "online"):
                    try:
                        from PIL import Image

                        with Image.open(master_front) as mf_im:
                            need_rmbg = not (mf_im.mode == "RGBA" and mf_im.getchannel("A").getextrema()[0] < 245)
                    except Exception:
                        need_rmbg = True
                    if need_rmbg:
                        _notify(on_progress, "graft:cutout")
                        ok_co, _ = remote_edit_image(
                            prompt="Remove background cleanly",
                            image_path=master_front,
                            out_path=master_cutout,
                            default_model=DEFAULT_REMOTE_RMBG_MODEL,
                            resolution="auto",
                            n=1,
                            fallback_models=("birefnet/v2",),
                            require_vpn=eff_vpn_gr,
                        )
                        if not ok_co or not master_cutout.is_file():
                            shutil.copy2(master_front, master_cutout)

            qual_tok = "draft" if opts.get("draft") else "hq"
            mv_tok = " | multiref" if (opts.get("multiref") or eff_online_gr in ("hybrid", "online")) else ""
            mod_tok = f" | model:{edit_model_gr}" if edit_model_gr else ""
            pose_tok = f" | pose:{opts['pose']}" if opts.get("pose") else ""
            reuse_tok = " | reuse-refs" if reuse_refs_gr else ""
            oct_tok = f" | octree:{opts['octree']}" if int(opts.get("octree") or 0) > 0 else ""

            full_glb = graft_dir / "full.glb"
            if not (reuse_refs_gr and full_glb.is_file()):
                _notify(on_progress, "graft:full_3d")
                res_full = native_gen_3d(
                    f"{prompt} | {full_glb} | img:{master_cutout} | {qual_tok}{mv_tok}{mod_tok}{pose_tok}{reuse_tok}{oct_tok}",
                    cwd=cwd,
                    server_manager=None,
                    state=None,
                    on_progress=on_progress,
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                )
                if not full_glb.is_file():
                    return f"error: graft full-body base build failed ({res_full}){vram_note}"

            slot_prompts = {
                "head": (
                    "Isolate ONLY this character's head, face, hair, and natural neck down to upper collarbones "
                    "on a plain solid light gray background with flat shadowless diffuse lighting; remove torso, chest, and arms"
                ),
                "hand_l": (
                    "Isolate ONLY this character's left hand and wrist (open hand with five cleanly separated fingers, "
                    "matching skin tone and material) centered on a plain solid light gray background with flat shadowless diffuse lighting"
                ),
                "hand_r": (
                    "Isolate ONLY this character's right hand and wrist (open hand with five cleanly separated fingers, "
                    "matching skin tone and material) centered on a plain solid light gray background with flat shadowless diffuse lighting"
                ),
                "foot_l": (
                    "Isolate ONLY this character's left foot/boot and ankle cleanly on a plain solid light gray background "
                    "with flat shadowless diffuse lighting"
                ),
                "foot_r": (
                    "Isolate ONLY this character's right foot/boot and ankle cleanly on a plain solid light gray background "
                    "with flat shadowless diffuse lighting"
                ),
            }
            slot_descs = {
                "head": f"{prompt} head face and neck only",
                "hand_l": f"{prompt} isolated left hand and wrist only",
                "hand_r": f"{prompt} isolated right hand and wrist only",
                "foot_l": f"{prompt} isolated left foot and ankle only",
                "foot_r": f"{prompt} isolated right foot and ankle only",
            }

            graft_tokens: list[str] = []
            for slot in graft_slots:
                part_ref = graft_dir / f"{slot}_front.png"
                part_glb = graft_dir / f"{slot}.glb"
                if not (reuse_refs_gr and part_ref.is_file()):
                    ok_iso = False
                    if eff_online_gr in ("hybrid", "online"):
                        _notify(on_progress, f"graft:{slot}_ref")
                        ok_iso, _ = remote_edit_image(
                            prompt=slot_prompts[slot],
                            image_path=master_cutout,
                            out_path=part_ref,
                            model_override=edit_model_gr,
                            fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                            require_vpn=eff_vpn_gr,
                        )
                    if not ok_iso or not part_ref.is_file():
                        _crop_extremity_ref(master_cutout, part_ref, slot)
                    else:
                        _clean_isolated_alpha_components(part_ref, keep_largest_only=True)
                if not part_ref.is_file():
                    continue
                if not (reuse_refs_gr and part_glb.is_file()):
                    _notify(on_progress, f"graft:{slot}_3d")
                    extra_s = " | face-focus | no-hand-focus" if slot == "head" else " | no-hand-focus"
                    res_s = native_gen_3d(
                        f"{slot_descs[slot]} | {part_glb} | img:{part_ref} | {qual_tok}{mv_tok}{mod_tok}{reuse_tok}{extra_s}",
                        cwd=cwd,
                        server_manager=None,
                        state=None,
                        on_progress=on_progress,
                        online_mode=online_mode,
                        require_vpn=require_vpn,
                    )
                    if not part_glb.is_file():
                        return f"error: graft {slot} build failed ({res_s}){vram_note}"
                graft_tokens.append(f"{slot}:{part_glb}")

            if not graft_tokens:
                return f"error: graft pipeline produced no extremity parts{vram_note}"

            graft_segs = [str(full_glb), str(out_path), *graft_tokens]
            if opts.get("anim"):
                graft_segs.append(f"anim:{opts['anim']}")
            if opts.get("preview"):
                graft_segs.append(f"preview:{opts['preview']}")
            gr_res = native_graft_glb(" | ".join(graft_segs), cwd=cwd, on_progress=on_progress)
            if gr_res.startswith("error:"):
                return f"{gr_res}{vram_note}"
            return f"{gr_res} | graft_dir={graft_dir}{vram_note}"

        if use_ai_3d and bool(opts.get("split")):
            from engine.remote import (
                DEFAULT_REMOTE_RMBG_MODEL,
                DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,
                normalize_online_mode,
                normalize_require_vpn,
                remote_edit_image,
            )

            if not blender_bin:
                return f"error: split 3D assembly requires blender on PATH{vram_note}"

            parts_dir = out_path.with_name(f"{out_path.stem}_parts")
            parts_dir.mkdir(parents=True, exist_ok=True)
            master_front = parts_dir / "00_master_front.png"
            img_size = min(1024, max(512, int(opts.get("width") or 1024)))
            eff_online_sp = normalize_online_mode(
                online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
            )
            eff_vpn_sp = normalize_require_vpn(
                require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
            )
            edit_model_sp = str(opts.get("model") or "").strip()
            split_mode = str(opts.get("split_mode") or "full")
            want_stitch = True if opts.get("stitch") is None else bool(opts.get("stitch"))
            reuse_refs = bool(opts.get("reuse_refs"))

            ref_img_str = opts["image"]
            if ref_img_str:
                src_front = resolve_cwd_path(ref_img_str, cwd)
                if not src_front.is_file():
                    return f"error: reference image not found: {src_front}{vram_note}"
                if opts.get("repose") and eff_online_sp in ("hybrid", "online"):
                    _notify(on_progress, "split:repose")
                    repose_p = _format_concept_prompt(prompt, pose=str(opts.get("pose") or "t"), view="front")
                    ok_rp, _ = remote_edit_image(
                        prompt=(
                            f"Preserve this exact character's face, hairstyle, proportions, and materials; "
                            f"re-pose into: {repose_p}"
                        ),
                        image_path=src_front,
                        out_path=master_front,
                        model_override=edit_model_sp,
                        fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                        require_vpn=eff_vpn_sp,
                    )
                    if not ok_rp or not master_front.is_file():
                        shutil.copy2(src_front, master_front)
                else:
                    shutil.copy2(src_front, master_front)
            else:
                _notify(on_progress, "split:concept")
                ok_c, msg_c = _generate_pose_checked_concept(
                    prompt=prompt,
                    out_path=master_front,
                    width=img_size,
                    height=img_size,
                    pose=str(opts.get("pose") or ""),
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                    on_progress=on_progress,
                )
                if not ok_c or not master_front.is_file():
                    return f"error: split concept image failed ({msg_c}){vram_note}"

            master_cutout = parts_dir / "00_master_cutout.png"
            has_alpha = False
            try:
                from PIL import Image

                with Image.open(master_front) as mf_im:
                    if mf_im.mode == "RGBA" and mf_im.getchannel("A").getextrema()[0] < 245:
                        has_alpha = True
            except Exception:
                has_alpha = False
            if has_alpha:
                shutil.copy2(master_front, master_cutout)
            elif reuse_refs and master_cutout.is_file() and _extract_foreground_bbox(master_cutout) is not None:
                pass
            elif eff_online_sp in ("hybrid", "online"):
                _notify(on_progress, "split:cutout")
                ok_co, _ = remote_edit_image(
                    prompt="Remove background cleanly",
                    image_path=master_front,
                    out_path=master_cutout,
                    default_model=DEFAULT_REMOTE_RMBG_MODEL,
                    resolution="auto",
                    n=1,
                    fallback_models=("birefnet/v2",),
                    require_vpn=eff_vpn_sp,
                )
                if not ok_co or not master_cutout.is_file():
                    shutil.copy2(master_front, master_cutout)
            else:
                shutil.copy2(master_front, master_cutout)

            full_box = _extract_foreground_bbox(master_cutout if master_cutout.is_file() else master_front)

            def _isolate_part(
                tag: str,
                out_png: Path,
                part_prompt: str,
                *,
                sam_first: bool = False,
                keep_largest: bool = True,
                sane_kw: dict[str, float] | None = None,
            ) -> tuple[bool, list[float] | None]:
                if eff_online_sp not in ("hybrid", "online"):
                    return False, None
                if reuse_refs and out_png.is_file():
                    cached_box = _extract_foreground_bbox(out_png)
                    if cached_box is not None:
                        cached_rel = _to_relative_bbox(cached_box, full_box)
                        if sane_kw is None or full_box is None or _bbox_is_sane(cached_rel, **sane_kw):
                            return True, cached_rel
                _notify(on_progress, f"split:{tag}_ref")
                if sam_first:
                    ok_iso, _ = remote_edit_image(
                        prompt=part_prompt,
                        image_path=master_front,
                        out_path=out_png,
                        model_override=edit_model_sp,
                        default_model="meta/sam-3.1/image",
                        resolution="auto",
                        n=1,
                        fallback_models=("bria/remove-background-guided", DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL),
                        require_vpn=eff_vpn_sp,
                    )
                else:
                    ok_iso, _ = remote_edit_image(
                        prompt=part_prompt,
                        image_path=master_front,
                        out_path=out_png,
                        model_override=edit_model_sp,
                        fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                        require_vpn=eff_vpn_sp,
                    )
                if not ok_iso or not out_png.is_file():
                    return False, None
                has_part_alpha = False
                try:
                    from PIL import Image

                    with Image.open(out_png) as po_im:
                        has_part_alpha = po_im.mode == "RGBA" and po_im.getchannel("A").getextrema()[0] < 245
                except Exception:
                    has_part_alpha = False
                if not has_part_alpha:
                    rm_tmp = out_png.with_suffix(".rmbg.png")
                    ok_rm, _ = remote_edit_image(
                        prompt="Remove background cleanly",
                        image_path=out_png,
                        out_path=rm_tmp,
                        default_model=DEFAULT_REMOTE_RMBG_MODEL,
                        resolution="auto",
                        n=1,
                        fallback_models=("birefnet/v2",),
                        require_vpn=eff_vpn_sp,
                    )
                    if ok_rm and rm_tmp.is_file():
                        rm_tmp.replace(out_png)
                    else:
                        rm_tmp.unlink(missing_ok=True)
                _clean_isolated_alpha_components(
                    out_png,
                    keep_largest_only=keep_largest,
                    min_ratio=0.08 if keep_largest else 0.12,
                )
                pbox = _extract_foreground_bbox(out_png)
                if sane_kw is not None and pbox is None:
                    return False, None
                rel = _to_relative_bbox(pbox, full_box)
                if sane_kw is not None and full_box is not None and not _bbox_is_sane(rel, **sane_kw):
                    return False, None
                return True, rel

            head_front = parts_dir / "head_front.png"
            hair_front = parts_dir / "hair_front.png"
            body_front = parts_dir / "body_front.png"
            torso_front = parts_dir / "torso_front.png"
            arm_l_front = parts_dir / "arm_l_front.png"
            arm_r_front = parts_dir / "arm_r_front.png"
            legs_front = parts_dir / "legs_front.png"

            separate_hair = False
            head_rel_bbox: list[float] | None = None
            hair_rel_bbox: list[float] | None = None

            if split_mode == "full" and eff_online_sp in ("hybrid", "online"):
                bare_ok, bare_rel = _isolate_part(
                    "head",
                    head_front,
                    (
                        "Isolate ONLY the bare head, face, ears, and upper neck cleanly WITHOUT hair "
                        "(smooth bald skull where hair would sit, preserving eyes, nose, mouth, and skin) "
                        "on a plain solid light gray background with flat shadowless diffuse lighting"
                    ),
                    keep_largest=True,
                    sane_kw={"min_w": 0.06, "min_h": 0.08, "max_w": 0.40, "max_h": 0.28, "min_z0": 0.68},
                )
                hair_ok, hair_rel = _isolate_part(
                    "hair",
                    hair_front,
                    "character hair, hairstyle, and bangs only without face or body",
                    sam_first=True,
                    keep_largest=False,
                    sane_kw={"min_w": 0.07, "min_h": 0.06, "max_w": 0.72, "max_h": 0.58, "min_z0": 0.35},
                )
                if bare_ok and hair_ok:
                    head_rel_bbox = bare_rel
                    hair_rel_bbox = hair_rel
                    separate_hair = True
                else:
                    comb_ok, comb_rel = _isolate_part(
                        "head",
                        head_front,
                        (
                            "Isolate ONLY the head, face, hair, and a straight vertical neck cylinder on a plain solid light gray "
                            "background with flat shadowless diffuse lighting; cleanly remove ALL shoulders, collarbones, chest, "
                            "torso, and any hair hanging below shoulder-top so the neck ends in a straight horizontal cut with no "
                            "flared collarbone dish"
                        ),
                        keep_largest=True,
                    )
                    if comb_ok:
                        head_rel_bbox = comb_rel
                    else:
                        _crop_upper_bust_ref(master_front, head_front)
            elif eff_online_sp in ("hybrid", "online"):
                comb_ok, comb_rel = _isolate_part(
                    "head",
                    head_front,
                    (
                        "Isolate ONLY the head, face, hair, and a straight vertical neck cylinder on a plain solid light gray "
                        "background with flat shadowless diffuse lighting; cleanly remove ALL shoulders, collarbones, chest, "
                        "torso, and any hair hanging below shoulder-top so the neck ends in a straight horizontal cut with no "
                        "flared collarbone dish"
                    ),
                    keep_largest=True,
                )
                if comb_ok:
                    head_rel_bbox = comb_rel
                else:
                    _crop_upper_bust_ref(master_front, head_front)
            else:
                _crop_upper_bust_ref(master_front, head_front)

            if not head_front.is_file():
                shutil.copy2(master_front, head_front)
            if head_rel_bbox is None and full_box is not None:
                cand_hb = _to_relative_bbox(_extract_foreground_bbox(head_front), full_box)
                if _bbox_is_sane(cand_hb, min_w=0.06, min_h=0.08, max_w=0.65, max_h=0.52):
                    head_rel_bbox = cand_hb

            deep_limbs_ok = False
            torso_rel_bbox: list[float] | None = None
            legs_rel_bbox: list[float] | None = None
            arm_l_rel_bbox: list[float] | None = None
            arm_r_rel_bbox: list[float] | None = None

            if split_mode == "full" and eff_online_sp in ("hybrid", "online"):
                torso_ok, torso_rel = _isolate_part(
                    "torso",
                    torso_front,
                    (
                        "Isolate ONLY the torso, shoulders, chest, waist, and hips/armor core on a plain solid light gray "
                        "background with flat shadowless diffuse lighting; cleanly remove the head, hair, both arms "
                        "from shoulder sockets outward, and legs below hip line"
                    ),
                    keep_largest=True,
                    sane_kw={"min_w": 0.08, "min_h": 0.14, "max_w": 0.65, "max_h": 0.58, "min_z0": 0.25, "max_z1": 0.88},
                )
                if torso_ok:
                    legs_ok, legs_rel = _isolate_part(
                        "legs",
                        legs_front,
                        (
                            "Isolate ONLY the legs, thighs, knees, calves, ankles, and feet from the waist/hips down "
                            "on a plain solid light gray background with flat shadowless diffuse lighting; cleanly remove "
                            "the upper torso, chest, arms, head, and hair"
                        ),
                        sam_first=False,
                        keep_largest=True,
                        sane_kw={"min_w": 0.08, "min_h": 0.22, "max_w": 0.78, "max_h": 0.66, "max_z1": 0.72},
                    )
                    arm_l_ok, arm_l_rel = _isolate_part(
                        "arm_l",
                        arm_l_front,
                        (
                            "Isolate ONLY the character's left arm and hand (on the right side of the image) from the "
                            "shoulder socket to fingertips on a plain solid light gray background with flat shadowless diffuse lighting; "
                            "cleanly remove the torso, head, hair, legs, and right arm"
                        ),
                        sam_first=False,
                        keep_largest=True,
                        sane_kw={"min_w": 0.04, "min_h": 0.06, "max_w": 0.55, "max_h": 0.55, "min_cx": 0.48},
                    )
                    arm_r_ok, arm_r_rel = _isolate_part(
                        "arm_r",
                        arm_r_front,
                        (
                            "Isolate ONLY the character's right arm and hand (on the left side of the image) from the "
                            "shoulder socket to fingertips on a plain solid light gray background with flat shadowless diffuse lighting; "
                            "cleanly remove the torso, head, hair, legs, and left arm"
                        ),
                        sam_first=False,
                        keep_largest=True,
                        sane_kw={"min_w": 0.04, "min_h": 0.06, "max_w": 0.55, "max_h": 0.55, "max_cx": 0.52},
                    )
                    if legs_ok and arm_l_ok and arm_r_ok:
                        deep_limbs_ok = True
                        torso_rel_bbox = torso_rel
                        legs_rel_bbox = legs_rel
                        arm_l_rel_bbox = arm_l_rel
                        arm_r_rel_bbox = arm_r_rel

            headless_ok = False
            body_rel_bbox: list[float] | None = None
            if not deep_limbs_ok:
                if eff_online_sp in ("hybrid", "online"):
                    ok_br, body_rel = _isolate_part(
                        "body",
                        body_front,
                        (
                            "Keep the exact same body, arms, hands, legs, proportions, skin/outfit, and standing pose from "
                            "this reference; cleanly remove ONLY the head, face, and hair above upper-neck leaving the full "
                            "straight vertical neck cylinder capped cleanly just below the jawline on a plain solid light gray "
                            "background with flat shadowless diffuse lighting"
                        ),
                        keep_largest=True,
                    )
                    if ok_br and body_front.is_file():
                        headless_ok = True
                        body_rel_bbox = body_rel
                    else:
                        shutil.copy2(master_front, body_front)
                else:
                    shutil.copy2(master_front, body_front)
                if body_rel_bbox is None and full_box is not None:
                    cand_bb = _to_relative_bbox(_extract_foreground_bbox(body_front), full_box)
                    if _bbox_is_sane(cand_bb, min_w=0.15, min_h=0.45, max_w=1.05, max_h=1.02):
                        body_rel_bbox = cand_bb

            qual_tok = "draft" if opts.get("draft") else "hq"
            mv_tok = " | multiref" if (opts.get("multiref") or eff_online_sp in ("hybrid", "online")) else ""
            mod_tok = f" | model:{edit_model_sp}" if edit_model_sp else ""
            pose_tok = f" | pose:{opts['pose']}" if opts.get("pose") else ""
            reuse_tok = " | reuse-refs" if reuse_refs else ""

            def _sculpt_part(
                tag: str,
                desc: str,
                part_glb: Path,
                part_ref: Path,
                *,
                extra_toks: str = "",
            ) -> tuple[bool, str]:
                _notify(on_progress, f"split:{tag}_3d")
                res_p = native_gen_3d(
                    f"{desc} | {part_glb} | img:{part_ref} | {qual_tok}{mv_tok}{mod_tok}{reuse_tok}{extra_toks}",
                    cwd=cwd,
                    server_manager=None,
                    state=None,
                    on_progress=on_progress,
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                )
                return part_glb.is_file(), res_p

            head_glb = parts_dir / "head.glb"
            asm_specs: list[tuple[str, Path, list[float] | None]] = []
            built_sockets: set[str] = {"head", "neck"}

            if deep_limbs_ok:
                torso_glb = parts_dir / "torso.glb"
                legs_glb = parts_dir / "legs.glb"
                arm_l_glb = parts_dir / "arm_l.glb"
                arm_r_glb = parts_dir / "arm_r.glb"
                ok_t, res_t = _sculpt_part(
                    "torso",
                    f"{prompt} isolated torso chest and hips only without head or limbs",
                    torso_glb,
                    torso_front,
                    extra_toks=pose_tok,
                )
                if not ok_t:
                    return f"error: split torso build failed ({res_t}){vram_note}"
                ok_lg, res_lg = _sculpt_part(
                    "legs",
                    f"{prompt} isolated pelvis legs and boots only",
                    legs_glb,
                    legs_front,
                    extra_toks=pose_tok,
                )
                if not ok_lg:
                    return f"error: split legs build failed ({res_lg}){vram_note}"
                ok_al, res_al = _sculpt_part(
                    "arm_l",
                    f"{prompt} isolated left arm and hand only",
                    arm_l_glb,
                    arm_l_front,
                    extra_toks=pose_tok,
                )
                if not ok_al:
                    return f"error: split arm_l build failed ({res_al}){vram_note}"
                ok_ar, res_ar = _sculpt_part(
                    "arm_r",
                    f"{prompt} isolated right arm and hand only",
                    arm_r_glb,
                    arm_r_front,
                    extra_toks=pose_tok,
                )
                if not ok_ar:
                    return f"error: split arm_r build failed ({res_ar}){vram_note}"
                base_glb = torso_glb
                base_bbox = torso_rel_bbox
                asm_specs.extend(
                    [
                        ("legs", legs_glb, legs_rel_bbox),
                        ("arm_l", arm_l_glb, arm_l_rel_bbox),
                        ("arm_r", arm_r_glb, arm_r_rel_bbox),
                    ]
                )
                built_sockets.update({"torso", "legs", "arm_l", "arm_r", "limbs"})
                head_socket = "neck"
            else:
                body_glb = parts_dir / "body.glb"
                body_desc = f"{prompt} headless body torso and limbs" if headless_ok else prompt
                ok_b, res_b = _sculpt_part(
                    "body",
                    body_desc,
                    body_glb,
                    body_front,
                    extra_toks=pose_tok,
                )
                if not ok_b:
                    return f"error: split body build failed ({res_b}){vram_note}"
                base_glb = body_glb
                base_bbox = body_rel_bbox
                built_sockets.add("body")
                head_socket = "neck" if headless_ok else "head"

            head_desc = f"{prompt} bare head face and neck only" if separate_hair else f"{prompt} head face and hair only"
            ok_h, res_h = _sculpt_part(
                "head",
                head_desc,
                head_glb,
                head_front,
                extra_toks=" | face-focus",
            )
            if not ok_h:
                return f"error: split head build failed ({res_h}){vram_note}"
            asm_specs.append((head_socket, head_glb, head_rel_bbox))

            if separate_hair:
                hair_glb = parts_dir / "hair.glb"
                ok_hr3, _ = _sculpt_part("hair", f"{prompt} hair only", hair_glb, hair_front)
                if ok_hr3:
                    asm_specs.append(("hair", hair_glb, hair_rel_bbox))
                    built_sockets.add("hair")

            extra_parts = [p.strip() for p in str(opts.get("parts") or "").split(",") if p.strip()]
            for p_sock in extra_parts:
                sock_clean = re.sub(r"[^a-z0-9_]+", "_", p_sock.lower()).strip("_") or "part"
                if sock_clean in built_sockets:
                    continue
                p_ref = parts_dir / f"{sock_clean}_front.png"
                p_glb = parts_dir / f"{sock_clean}.glb"
                p_rel_bbox: list[float] | None = None
                if eff_online_sp in ("hybrid", "online"):
                    ok_ep, p_rel_bbox = _isolate_part(
                        sock_clean,
                        p_ref,
                        p_sock,
                        sam_first=True,
                        keep_largest=False,
                    )
                    if not ok_ep:
                        continue
                else:
                    shutil.copy2(master_front, p_ref)
                ok_ep3, _ = _sculpt_part(sock_clean, f"{prompt} {p_sock} only", p_glb, p_ref)
                if ok_ep3:
                    asm_specs.append((sock_clean, p_glb, p_rel_bbox))
                    built_sockets.add(sock_clean)

            asm_segs = [str(base_glb), str(out_path)]
            all_bboxes_ok = base_bbox is not None and all(pb is not None for _s, _p, pb in asm_specs)
            for s_name, p_path, p_bbox in asm_specs:
                if all_bboxes_ok and p_bbox is not None:
                    b_txt = ",".join(f"{v:.5f}" for v in p_bbox)
                    asm_segs.append(f"{s_name}:{p_path}@bbox:{b_txt}")
                else:
                    asm_segs.append(f"{s_name}:{p_path}")

            if opts.get("anim"):
                asm_segs.append(f"anim:{opts['anim']}")
            if opts.get("preview"):
                asm_segs.append(f"preview:{opts['preview']}")

            _notify(on_progress, "split:assemble")
            asm_res = native_assemble_glb(
                " | ".join(asm_segs),
                cwd=cwd,
                on_progress=on_progress,
                stitch=want_stitch,
                base_bbox=base_bbox if all_bboxes_ok else None,
            )
            if asm_res.startswith("error:"):
                return f"{asm_res}{vram_note}"
            return f"{asm_res} | split_dir={parts_dir}{vram_note}"

        if use_ai_3d:
            ref_img_str = opts["image"]
            refs_dir_str = str(opts.get("refs_dir") or "").strip()
            concept_note = ""
            resolved_refs_dir: Path | None = None

            if refs_dir_str:
                resolved_refs_dir = resolve_cwd_path(refs_dir_str, cwd)
                ref_list = _resolve_refs_dir_images(resolved_refs_dir)
                if not ref_list:
                    return f"error: reference directory has no images: {resolved_refs_dir}{vram_note}"
                if ref_img_str:
                    ref_path = resolve_cwd_path(ref_img_str, cwd)
                    if not ref_path.is_file():
                        return f"error: reference image not found: {ref_path}{vram_note}"
                    ref_img_str = str(ref_path)
                else:
                    ref_img_str = str(ref_list[0])
                concept_note = f" | refs={resolved_refs_dir} ({len(ref_list)} views)"
            elif opts.get("multiref"):
                from engine.remote import (
                    DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,
                    normalize_online_mode,
                    normalize_require_vpn,
                    remote_edit_image,
                )

                img_size = min(1024, max(512, int(opts.get("width") or 512)))
                resolved_refs_dir = out_path.with_name(f"{out_path.stem}_refs")
                resolved_refs_dir.mkdir(parents=True, exist_ok=True)
                reuse_mv_refs = bool(opts.get("reuse_refs"))
                if not reuse_mv_refs:
                    for old_ref in resolved_refs_dir.glob("0[0-9]_*.*"):
                        old_ref.unlink(missing_ok=True)
                front_p = resolved_refs_dir / "01_front.png"
                eff_online_mv = normalize_online_mode(
                    online_mode if online_mode is not None else get_env_first("GIN_ONLINE_MODE", default="offline")
                )
                eff_vpn_mv = normalize_require_vpn(
                    require_vpn if require_vpn is not None else get_env_first("GIN_REQUIRE_VPN", default="mullvad")
                )
                edit_model_mv = str(opts.get("model") or "").strip()

                if ref_img_str:
                    src_front = resolve_cwd_path(ref_img_str, cwd)
                    if not src_front.is_file():
                        return f"error: reference image not found: {src_front}{vram_note}"
                    if opts.get("repose") and eff_online_mv in ("hybrid", "online"):
                        _notify(on_progress, "repose:front")
                        repose_p = _format_concept_prompt(prompt, pose=str(opts.get("pose") or "t"), view="front")
                        ok_rp, _ = remote_edit_image(
                            prompt=(
                                f"Preserve this exact character's face, hairstyle, proportions, and materials; "
                                f"re-pose into: {repose_p}"
                            ),
                            image_path=src_front,
                            out_path=front_p,
                            model_override=edit_model_mv,
                            fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                            require_vpn=eff_vpn_mv,
                        )
                        if not ok_rp or not front_p.is_file():
                            shutil.copy2(src_front, front_p)
                    else:
                        shutil.copy2(src_front, front_p)
                else:
                    _notify(on_progress, "concept:front")
                    ok_f, msg_f = _generate_pose_checked_concept(
                        prompt=prompt,
                        out_path=front_p,
                        width=img_size,
                        height=img_size,
                        pose=str(opts.get("pose") or ""),
                        view="front",
                        online_mode=online_mode,
                        require_vpn=require_vpn,
                        on_progress=on_progress,
                    )
                    if not ok_f or not front_p.is_file():
                        return f"error: multiref front image failed ({msg_f}){vram_note}"

                gen_count = 1
                used_remote_mv = False
                mv_views = (
                    ((2, "side_left"), (3, "side_right"), (4, "back"))
                    if eff_online_mv in ("hybrid", "online")
                    else ((2, "side"), (3, "back"))
                )
                for view_idx, view_name in mv_views:
                    vp = resolved_refs_dir / f"0{view_idx}_{view_name}.png"
                    if reuse_mv_refs and vp.is_file() and vp.stat().st_size > 64:
                        gen_count += 1
                        continue
                    _notify(on_progress, f"concept:{view_name}")
                    ok_v = False
                    if eff_online_mv in ("hybrid", "online"):
                        part_cue = f"{prompt} {Path(ref_img_str).name if ref_img_str else ''}".lower()
                        is_isolated_part = bool(
                            re.search(
                                r"\b(?:head|face|skull|hair|helmet|hat|crown|cape|cloak|wings|backpack|pauldron|shoulder|sword|weapon|staff|shield|torso|chest|limbs?|arms?|arm_l|arm_r|legs?|hand|hands|foot|feet|boots?)\b",
                                part_cue,
                            )
                        )
                        side_dir = "right" if view_name == "side_right" else "left"
                        if is_isolated_part:
                            subj_label = prompt or "isolated object part"
                            turn_instr = (
                                f"Keep only this exact isolated {subj_label} with the same shape, colors, and materials "
                                f"from this front reference without adding extra body parts or outfits; render a strict {side_dir} "
                                f"side profile orthographic view on a plain solid light gray background, flat shadowless diffuse lighting, no highlights"
                                if view_name != "back"
                                else f"Keep only this exact isolated {subj_label} with the same shape, colors, and materials "
                                f"from this front reference without adding extra body parts or outfits; render a strict rear "
                                f"back orthographic view facing away on a plain solid light gray background, flat shadowless diffuse lighting, no highlights"
                            )
                        else:
                            turn_instr = (
                                f"Keep the exact same character identity, hairstyle, proportions, colors, and materials "
                                f"from this front reference; render a strict {side_dir} side profile orthographic view in the "
                                f"exact same pose on a plain solid light gray background, flat shadowless diffuse lighting, no highlights"
                                if view_name != "back"
                                else f"Keep the exact same character identity, hairstyle, proportions, outfit back details, and "
                                f"colors from this front reference; render a strict rear back orthographic view facing away from the camera "
                                f"in the exact same pose on a plain solid light gray background, flat shadowless diffuse lighting, no highlights"
                            )
                        ok_v, _msg_rv = remote_edit_image(
                            prompt=turn_instr,
                            image_path=front_p,
                            out_path=vp,
                            model_override=edit_model_mv,
                            fallback_models=(DEFAULT_REMOTE_UNCENSORED_EDIT_MODEL,),
                            require_vpn=eff_vpn_mv,
                        )
                        if ok_v and vp.is_file():
                            used_remote_mv = True
                    if (not ok_v or not vp.is_file()) and eff_online_mv != "online":
                        ok_v, _msg_v = _run_2d_generation(
                            prompt=_format_concept_prompt(prompt, pose=str(opts.get("pose") or ""), view=view_name),
                            out_path=vp,
                            width=img_size,
                            height=img_size,
                            online_mode=online_mode,
                            require_vpn=require_vpn,
                        )
                    if ok_v and vp.is_file():
                        gen_count += 1
                ref_img_str = str(front_p)
                mv_tag = "remote-edit" if used_remote_mv else "local"
                concept_note = f" | refs={resolved_refs_dir} ({gen_count} views, {mv_tag})"
                _notify(on_progress, f"refs ready ({gen_count})")
            elif ref_img_str:
                ref_path = resolve_cwd_path(ref_img_str, cwd)
                if not ref_path.is_file():
                    return f"error: reference image not found: {ref_path}{vram_note}"
                ref_img_str = str(ref_path)
            elif "{image}" in cmd_tpl:
                concept_path = out_path.with_suffix(".concept.png")
                img_size = min(1024, max(512, int(opts.get("width") or 512)))
                _notify(on_progress, "concept")
                ok_img, msg_img = _generate_pose_checked_concept(
                    prompt=prompt,
                    out_path=concept_path,
                    width=img_size,
                    height=img_size,
                    pose=str(opts.get("pose") or ""),
                    online_mode=online_mode,
                    require_vpn=require_vpn,
                    on_progress=on_progress,
                )
                if not ok_img or not concept_path.is_file():
                    return f"error: auto concept image for Text->3D failed ({msg_img}); pass | img:<ref.png> or use blender:<prompt>{vram_note}"
                ref_img_str = str(concept_path)
                concept_note = f" | concept={concept_path}"
                _notify(on_progress, "concept ready")

            _notify(on_progress, "mesh+paint")
            argv = _render_cmd_argv(cmd_tpl, prompt=prompt, out_path=out_path, image=ref_img_str)
            humanoid_hq = is_humanoid_prompt(prompt) and not bool(opts.get("draft"))
            eff_hq = bool(opts.get("hq")) or humanoid_hq
            is_hy3d = any("hunyuan3d_cli" in tok for tok in argv)
            if is_hy3d:
                if resolved_refs_dir is not None and "--refs-dir" not in argv:
                    argv.extend(["--refs-dir", str(resolved_refs_dir)])
                if bool(opts.get("draft")):
                    req_octree = str(int(opts["octree"])) if int(opts.get("octree") or 0) > 0 else "352"
                    for k, v in (("--steps", "24"), ("--octree-res", req_octree), ("--faces", "30000"), ("--views", "6")):
                        if k not in argv:
                            argv.extend([k, v])
                elif eff_hq:
                    req_faces = int(opts.get("faces") or 0)
                    req_octree = int(opts.get("octree") or 0)
                    target_faces = str(req_faces or (70000 if (humanoid_hq and not opts.get("hq")) else 50000))
                    target_octree = str(req_octree or (464 if humanoid_hq else 448))
                    for k, v in (
                        ("--steps", "36" if opts.get("hq") and not humanoid_hq else "40"),
                        ("--res", "512"),
                        ("--faces", target_faces),
                        ("--octree-res", target_octree),
                        ("--views", "8"),
                        ("--guidance", "6.0" if humanoid_hq else "5.5"),
                    ):
                        if k not in argv:
                            argv.extend([k, v])
                else:
                    if int(opts.get("faces") or 0) > 0 and "--faces" not in argv:
                        argv.extend(["--faces", str(int(opts["faces"]))])
                    if int(opts.get("octree") or 0) > 0 and "--octree-res" not in argv:
                        argv.extend(["--octree-res", str(int(opts["octree"]))])
                if (bool(opts.get("face_focus")) or (humanoid_hq and not bool(opts.get("draft")))) and "--face-focus" not in argv:
                    argv.append("--face-focus")
                is_single_part_prompt = bool(
                    re.search(r"\b(?:only|headless|head face|bare head|hair only|torso chest|legs and boots|left arm|right arm)\b", low_prompt)
                )
                want_hand_focus = (
                    bool(opts["hand_focus"])
                    if opts.get("hand_focus") is not None
                    else (humanoid_hq and not bool(opts.get("draft")) and not is_single_part_prompt)
                )
                if want_hand_focus and "--hand-focus" not in argv:
                    argv.append("--hand-focus")
            timeout_s = 900 if eff_hq else 600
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


def native_build_character(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Assemble modular humanoid character GLB natively — supports `archetype=<ranger|rogue|warden|paladin>`, `mpfb:<preset>`, heroic proportions, CC0 PBR skins/assets, hair controls, Blender `armor_kit` & `cloth_mod` finish stack."""
    import json as _json
    import shutil as _shutil
    import subprocess as _sp
    from gintools.character_archetypes import get_archetype
    from gintools.character_layers import assemble_hero_glb
    from gintools.cloth_mod import run_cloth_mod

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 2:
        return (
            "error: usage: build_character <archetype=<assassin|ranger|rogue|warden|paladin>|mpfb:<preset>|body.glb> | <out.glb> "
            "[| proportions=default|heroic|stylized|curvy|hourglass,rig=1,cape_bones=4,weapon=sword,clips=idle_breathe;walk_cycle;combat_ready;rom_test,theme=...,skin_mhmat=...,assets=a;b;c,armor_kit=ranger,style=...,eye=...]"
        )
    base_dir = Path(cwd) if cwd else Path.cwd()
    out_p = Path(parts[1]) if Path(parts[1]).is_absolute() else base_dir / parts[1]
    opts: dict[str, str] = {}
    if len(parts) >= 3:
        raw_opt = parts[2]
        recipe_json = ""
        if "hair_recipe=" in raw_opt:
            pre, post = raw_opt.split("hair_recipe=", 1)
            raw_opt = pre.strip(" ,")
            recipe_json = post.strip()
        for tok in raw_opt.split(","):
            if "=" in tok:
                k, v = tok.split("=", 1)
                opts[k.strip().lower()] = v.strip()
        if recipe_json:
            opts["hair_recipe"] = recipe_json

    body_spec = parts[0]
    arch_cfg: dict[str, Any] | None = None
    if body_spec.lower().startswith("archetype="):
        arch_name = body_spec.split("=", 1)[1].strip()
        arch_cfg = get_archetype(arch_name)
        body_spec = f"mpfb:{arch_cfg['preset']}"
        opts.setdefault("proportions", arch_cfg["proportions"])
        opts.setdefault("skin_mhmat", arch_cfg["skin_mhmat"])
        opts.setdefault("skin", arch_cfg["skin_tone"])
        opts.setdefault("eye", arch_cfg["eye_color"])
        opts.setdefault("hair_color", arch_cfg["hair_color"])
        opts.setdefault("style", arch_cfg["style"])
        opts.setdefault("garment_style", arch_cfg["garment_style"])
        opts.setdefault("armor_kit", arch_cfg["armor_kit"])
        opts.setdefault("theme", arch_cfg["theme"])
        opts.setdefault("assets", ";".join(arch_cfg["assets"]))
        if arch_cfg.get("rig"):
            opts.setdefault("rig_out", "1")
        if arch_cfg.get("cape_bones"):
            opts.setdefault("cape_bones", str(arch_cfg["cape_bones"]))
        if arch_cfg.get("weapon"):
            opts.setdefault("weapon", str(arch_cfg["weapon"]))
        if arch_cfg.get("clips"):
            opts.setdefault("clips", str(arch_cfg["clips"]).replace(",", ";"))

    if body_spec.lower().startswith("mpfb:"):
        preset = body_spec.split(":", 1)[1].strip() or "elena"
        blender_bin = _shutil.which("blender")
        mpfb_script = Path(__file__).resolve().parents[1] / "gintools" / "mpfb_character.py"
        if not blender_bin or not mpfb_script.is_file():
            return "error: blender or gintools/mpfb_character.py not available for mpfb: preset generation"
        body_p = out_p.with_suffix(".mpfb_base.glb")
        cmd = [blender_bin, "--background", "--python", str(mpfb_script), "--", "--preset", preset, "--out", str(body_p)]
        if opts.get("proportions"):
            cmd.extend(["--proportions", opts["proportions"]])
        if opts.get("triangle"):
            cmd.extend(["--triangle", opts["triangle"].replace(";", ",")])
        if opts.get("sliders"):
            cmd.extend(["--sliders", opts["sliders"].replace(";", ",")])
        if opts.get("dna"):
            dna_p = Path(opts["dna"]) if Path(opts["dna"]).is_absolute() else base_dir / opts["dna"]
            cmd.extend(["--dna", str(dna_p)])
        if opts.get("skin_mhmat"):
            cmd.extend(["--skin-mhmat", opts["skin_mhmat"]])
        if opts.get("assets"):
            cmd.extend(["--assets", opts["assets"].replace(";", ",")])
        # Note: static build_character uses modular_rig afterward when rig_out/rig is requested!
        if opts.get("rig") and opts["rig"].lower() not in ("1", "true", "yes", "0", "false", "no"):
            cmd.extend(["--rig", opts["rig"]])
        if on_progress:
            on_progress(f"mpfb_character:{preset}")
        proc = _sp.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not body_p.is_file():
            return f"error: mpfb_character failed: {(proc.stderr or proc.stdout)[-300:]}"
    else:
        body_p = Path(body_spec) if Path(body_spec).is_absolute() else base_dir / body_spec

    ref_s = opts.get("ref") or opts.get("ref_mesh") or ""
    ref_p = (Path(ref_s) if Path(ref_s).is_absolute() else base_dir / ref_s) if ref_s else None
    recipe = _json.loads(opts["hair_recipe"]) if opts.get("hair_recipe") else None
    if on_progress:
        on_progress(f"build_character:{opts.get('style', 'parted_lush')}")
    stats = assemble_hero_glb(
        body_p,
        out_p,
        style=opts.get("style", "parted_lush"),
        hair_color=opts.get("hair_color", opts.get("hair", "chestnut")),
        eye_color=opts.get("eye", opts.get("eye_color", "hazel")),
        garment_color=opts.get("garment", opts.get("garment_color", "forest")),
        garment_style=opts.get("garment_style", "dress_draped"),
        pants_color=opts.get("pants", opts.get("pants_color", "charcoal")),
        skin_tone=opts.get("skin", opts.get("skin_tone", "peach")),
        gender_style=opts.get("gender", opts.get("gender_style", "")),
        stubble=float(opts.get("stubble", 0.0)),
        beard=opts.get("beard", "none"),
        morph=opts.get("morph", "realistic"),
        ref_mesh=ref_p,
        wrap_head_blend=float(opts.get("wrap_head_blend", 0.34)),
        wrap_body_blend=float(opts.get("wrap_body_blend", 1.0)),
        hair_recipe=recipe,
        hair_stiffness=(float(opts["stiffness"]) if "stiffness" in opts else None),
        root_opacity=float(opts.get("root_opacity", 0.88)),
        tip_alpha=float(opts.get("tip_alpha", 1.0)),
        fabric=opts.get("fabric", "linen"),
        n_cards=int(opts.get("cards", 1200)),
        armor_kit=opts.get("armor_kit", ""),
        theme=opts.get("theme", "ranger"),
    )
    if arch_cfg and arch_cfg.get("cloth_mod_stack") and opts.get("no_drape", "").lower() not in ("1", "true", "yes"):
        cm_results = []
        for layer_nm, ops_s in arch_cfg["cloth_mod_stack"]:
            try:
                cm_results.append(run_cloth_mod(out_p, layer_nm, ops_s, out_p))
            except Exception as exc:
                cm_results.append({"ok": False, "layer": layer_nm, "error": str(exc)[:180]})
        stats["cloth_mod_stack"] = cm_results

    # Optional one-shot modular auto-rigging (53-bone MPFB2 + `cape_01..04` + weapon + animations!)
    want_rig = opts.get("rig_out", "").lower() in ("1", "true", "yes") or opts.get("rig", "").lower() in ("1", "true", "yes")
    if want_rig and opts.get("no_rig", "").lower() not in ("1", "true", "yes"):
        from gintools.modular_rig import run_modular_rig
        from gintools.rig_animate import run_rig_anim
        from gintools.rigid_attach import run_rigid_attach

        preset_nm = (body_spec.split(":", 1)[1].strip() if body_spec.lower().startswith("mpfb:") else "elena") or "elena"
        prop_nm = opts.get("proportions", "default") or "default"
        donor_p = Path(f"/tmp/mpfb_donor_{preset_nm}_{prop_nm}.glb")
        blender_bin = _shutil.which("blender")
        mpfb_script = Path(__file__).resolve().parents[1] / "gintools" / "mpfb_character.py"
        if not donor_p.is_file() and blender_bin and mpfb_script.is_file():
            if on_progress:
                on_progress(f"build_character:donor:{preset_nm}_{prop_nm}")
            d_cmd = [
                blender_bin, "--background", "--python", str(mpfb_script), "--",
                "--preset", preset_nm, "--proportions", prop_nm, "--rig", "game_engine", "--out", str(donor_p),
            ]
            _sp.run(d_cmd, capture_output=True, text=True, timeout=120)
        if donor_p.is_file():
            try:
                if on_progress:
                    on_progress("build_character:modular_rig")
                cb = int(opts.get("cape_bones", "4"))
                stats["modular_rig"] = run_modular_rig(out_p, donor_p, out_p, cape_bones=cb, pin_top=0.12)
                wp = opts.get("weapon", "").strip()
                if wp and wp.lower() not in ("none", "0", "false"):
                    repo_root = Path(__file__).resolve().parents[1]
                    _weapon_map = {
                        "crudesword": repo_root / "assets/library/packs/equipment01/clothes/joepal_crude_sword/crudesword.obj",
                        "sword": repo_root / "assets/library/packs/equipment01/clothes/joepal_crude_sword/crudesword.obj",
                        "dagger": repo_root / "assets/library/packs/equipment01/clothes/o4saken_dagger/dagger.obj",
                    }
                    wp_path = _weapon_map.get(wp.lower()) or (Path(wp) if Path(wp).is_absolute() else base_dir / wp)
                    if wp_path.is_file():
                        if on_progress:
                            on_progress(f"build_character:weapon:{wp}")
                        stats["weapon"] = run_rigid_attach(
                            out_p, "hand_r", wp_path, out_p, scale=1.12, align="grip", rot_deg=(0, 0, -52), offset=(0.0, 0.0, -0.014), part_name="Attached_Sword"
                        )
                clips_raw = opts.get("clips", "").replace(";", ",").strip()
                if clips_raw and clips_raw.lower() not in ("none", "0", "false"):
                    from gintools.anim_retarget import list_anim_library, run_retarget_anim

                    ual_hit = next((it for it in list_anim_library() if "animationlibrary_godot_standard" in it["name"].lower() or "ual" in it["name"].lower()), None)
                    if ual_hit and opts.get("anim_source", "auto").lower() != "procedural":
                        if on_progress:
                            on_progress("build_character:retarget_ual")
                        ual_clips = opts.get("ual_clips", "Idle_Loop,Walk_Loop,Jog_Fwd_Loop,Sprint_Loop,Sword_Idle,Sword_Attack,Roll,Crouch_Fwd_Loop").replace(";", ",")
                        stats["retarget_anim"] = run_retarget_anim(out_p, ual_hit["path"], out_p, clips=ual_clips, grip="hand_r" if wp else "auto")
                    else:
                        if on_progress:
                            on_progress(f"build_character:rig_anim:{clips_raw}")
                        stats["rig_anim"] = run_rig_anim(out_p, clips_raw, out_p, fps=24, grip="hand_r" if wp else "auto")
            except Exception as exc:
                stats["rig_error"] = str(exc)[:300]
    return _json.dumps(stats)


def native_asset_search(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Search local `.mhclo`/`.glb` assets + official CC0 MakeHuman/Quaternius packs; optionally install a CC0 pack."""
    import json as _json
    from gintools.asset_library import install_pack, search_assets

    raw = (spec or "").strip()
    if raw.lower().startswith("install "):
        pid = raw[8:].strip().split()[0]
        if on_progress:
            on_progress(f"asset_install:{pid}")
        return _json.dumps(install_pack(pid, cc0_only=True))
    res = search_assets(raw)
    return _json.dumps(res)


def native_cloth_mod(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Sculpt/drape/collide/tuck/clear/mask any garment layer inside a GLB via headless Blender."""
    import json as _json
    from gintools.cloth_mod import run_cloth_mod

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 3:
        return (
            "error: usage: cloth_mod <in.glb> | <layer_name> | "
            "<relax|inflate|shrinkwrap|tuck|drape|mask_under|transfer_weights|folds|flare|cinch|billow>[:k=v,...][;...] [| <out.glb>]"
        )
    base_dir = Path(cwd) if cwd else Path.cwd()
    in_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    layer = parts[1]
    ops_spec = parts[2]
    out_p = (Path(parts[3]) if Path(parts[3]).is_absolute() else base_dir / parts[3]) if len(parts) >= 4 else in_p
    if on_progress:
        on_progress(f"cloth_mod:{layer}")
    return _json.dumps(run_cloth_mod(in_p, layer, ops_spec, out_p))


def native_hybrid_outfit(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Best-of-both-worlds hybrid: keep sculpted AI/artist outfit mesh + swap in crisp MPFB2 PBR head/eyes/brows/lashes/hair + optional gloved hands."""
    import json as _json
    from gintools.hybrid_outfit import run_hybrid_outfit

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 3:
        return "error: usage: hybrid_outfit <sculpted_outfit.glb> | <mpfb_hero.glb> | <out.glb> [| swap_hands=1,head_scale=0.99]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    o_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    h_p = Path(parts[1]) if Path(parts[1]).is_absolute() else base_dir / parts[1]
    out_p = Path(parts[2]) if Path(parts[2]).is_absolute() else base_dir / parts[2]
    opts: dict[str, str] = {}
    if len(parts) >= 4:
        for tok in parts[3].split(","):
            if "=" in tok:
                k, v = tok.split("=", 1)
                opts[k.strip().lower()] = v.strip()
    swap_hands = opts.get("swap_hands", "1").lower() not in ("0", "false", "no")
    head_scale = float(opts.get("head_scale", 0.99))
    rig_s = opts.get("rig_from") or opts.get("rig") or ""
    rig_p = (Path(rig_s) if Path(rig_s).is_absolute() else base_dir / rig_s) if rig_s else None
    if on_progress:
        on_progress(f"hybrid_outfit:{out_p.name}")
    return _json.dumps(run_hybrid_outfit(o_p, h_p, out_p, rig_from_glb=rig_p, swap_hands=swap_hands, head_scale=head_scale))


def native_attach_part(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Attach any standalone rigid prop/armor (.glb/.obj/.stl) 100% onto a single skeleton bone (`lochara` pattern)."""
    import json as _json
    from gintools.rigid_attach import run_rigid_attach

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 3:
        return "error: usage: attach_part <hero_rigged.glb> | <bone_name> | <part.glb|obj|stl> [| <out.glb>] [| scale=1,offset=0,0,0,rot=0,0,0,align=auto]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    h_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    bone = parts[1]
    p_p = Path(parts[2]) if Path(parts[2]).is_absolute() else base_dir / parts[2]
    out_p = h_p
    opts_str = ""
    if len(parts) >= 4:
        if "=" in parts[3] and not parts[3].lower().endswith((".glb", ".gltf")):
            opts_str = parts[3]
        else:
            out_p = Path(parts[3]) if Path(parts[3]).is_absolute() else base_dir / parts[3]
            if len(parts) >= 5:
                opts_str = parts[4]
    opts: dict[str, str] = {}
    if opts_str:
        cur_k = ""
        for tok in opts_str.split(","):
            if "=" in tok:
                k, v = tok.split("=", 1)
                cur_k = k.strip().lower()
                opts[cur_k] = v.strip()
            elif cur_k in ("offset", "rot"):
                opts[cur_k] = opts[cur_k] + "," + tok.strip()
    def _v3(s: str) -> tuple[float, float, float]:
        vals = [float(x) for x in s.split(",") if x.strip()]
        while len(vals) < 3:
            vals.append(0.0)
        return (vals[0], vals[1], vals[2])
    scale = float(opts.get("scale", "1.0"))
    offset = _v3(opts.get("offset", "0,0,0"))
    rot_deg = _v3(opts.get("rot", "0,0,0"))
    align = opts.get("align", "auto")
    part_name = opts.get("name", "")
    if on_progress:
        on_progress(f"attach_part:{bone}:{p_p.name}")
    try:
        return _json.dumps(
            run_rigid_attach(h_p, bone, p_p, out_p, scale=scale, offset=offset, rot_deg=rot_deg, align=align, part_name=part_name)
        )
    except Exception as exc:
        return f"error: attach_part failed: {exc}"


def native_rig_anim(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Bake real looping skeletal glTF animation clips onto any 53-bone rigged character GLB."""
    import json as _json
    from gintools.rig_animate import CLIP_PRESETS, run_rig_anim

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 2:
        return f"error: usage: rig_anim <rigged.glb> | <{','.join(CLIP_PRESETS)}> [| <out.glb>] [| fps=24]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    in_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    clips = parts[1]
    out_p = in_p
    fps = 24
    if len(parts) >= 3:
        if parts[2].lower().startswith("fps="):
            fps = int(parts[2].split("=", 1)[1])
        else:
            out_p = Path(parts[2]) if Path(parts[2]).is_absolute() else base_dir / parts[2]
            if len(parts) >= 4 and parts[3].lower().startswith("fps="):
                fps = int(parts[3].split("=", 1)[1])
    if on_progress:
        on_progress(f"rig_anim:{clips}")
    try:
        return _json.dumps(run_rig_anim(in_p, clips, out_p, fps=fps))
    except Exception as exc:
        return f"error: rig_anim failed: {exc}"


def native_modular_rig(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Bind any clean multi-layer modular character GLB onto a 53-bone MPFB2 rig + `cape_01..04` physics cape + auto `mask_under`."""
    import json as _json
    from gintools.modular_rig import run_modular_rig

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 3:
        return "error: usage: modular_rig <modular.glb> | <rigged_donor.glb> | <out.glb> [| cape_bones=4,pin_top=0.12]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    in_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    don_p = Path(parts[1]) if Path(parts[1]).is_absolute() else base_dir / parts[1]
    out_p = Path(parts[2]) if Path(parts[2]).is_absolute() else base_dir / parts[2]
    cape_bones = 4
    pin_top = 0.12
    if len(parts) >= 4:
        for kv in parts[3].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k.strip().lower() == "cape_bones":
                    cape_bones = int(v.strip())
                elif k.strip().lower() == "pin_top":
                    pin_top = float(v.strip())
    if on_progress:
        on_progress(f"modular_rig:{out_p.name}")
    try:
        return _json.dumps(run_modular_rig(in_p, don_p, out_p, cape_bones=cape_bones, pin_top=pin_top))
    except Exception as exc:
        return f"error: modular_rig failed: {exc}"


def native_cape_rig(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Attach a real 4-bone articulated physics cape chain (`cape_01..04`) onto a separate cape layer in a rigged GLB."""
    import json as _json
    from gintools.cape_rig import run_cape_rig

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 1:
        return "error: usage: cape_rig <rigged.glb> [| <layer=auto>] [| <out.glb>] [| bones=4,pin_top=0.12]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    in_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    layer = parts[1] if len(parts) >= 2 and "=" not in parts[1] else "auto"
    out_p = Path(parts[2]) if len(parts) >= 3 and "=" not in parts[2] else in_p
    if len(parts) >= 3 and not Path(parts[2]).is_absolute() and "=" not in parts[2]:
        out_p = base_dir / parts[2]
    bones = 4
    pin_top = 0.12
    for tok in parts[1:]:
        if "=" in tok:
            for kv in tok.split(","):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    if k.strip().lower() == "bones":
                        bones = int(v.strip())
                    elif k.strip().lower() == "pin_top":
                        pin_top = float(v.strip())
    if on_progress:
        on_progress(f"cape_rig:{layer}")
    try:
        return _json.dumps(run_cape_rig(in_p, out_p, layer=layer, bones=bones, pin_top=pin_top))
    except Exception as exc:
        return f"error: cape_rig failed: {exc}"


def native_retarget_anim(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Retarget real CC0/Mixamo/BVH humanoid animations (.glb/.gltf/.fbx/.bvh) onto any 53/57-bone rigged character GLB."""
    import json as _json
    from gintools.anim_retarget import list_anim_library, run_retarget_anim

    raw = (spec or "").strip()
    if raw.lower() in ("list", "ls", "library"):
        return _json.dumps({"library": list_anim_library()})
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    if len(parts) < 2:
        return "error: usage: retarget_anim <target_rigged.glb> | <source_anim.glb|fbx|bvh|alias> [| clips=all] [| <out.glb>] [| grip=auto,fps=24]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    tgt_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    src_s = parts[1]
    clips = "all"
    out_p = tgt_p
    grip = "auto"
    fps = 24
    append = False
    for tok in parts[2:]:
        if "=" in tok:
            for kv in tok.split(","):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    kl, vs = k.strip().lower(), v.strip()
                    if kl == "clips":
                        clips = vs.replace(";", ",")
                    elif kl == "grip":
                        grip = vs
                    elif kl == "fps":
                        fps = int(vs)
                    elif kl == "append":
                        append = vs.lower() in ("1", "true", "yes")
        else:
            out_p = Path(tok) if Path(tok).is_absolute() else base_dir / tok
    if on_progress:
        on_progress(f"retarget_anim:{src_s}")
    try:
        return _json.dumps(run_retarget_anim(tgt_p, src_s, out_p, clips=clips, grip=grip, append_clips=append, fps=fps))
    except Exception as exc:
        return f"error: retarget_anim failed: {exc}"


def native_penta_char(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """One-shot CC0 character: penta_base -> 60-bone rig -> UAL anims -> optional 10 bipolar region sliders + custom_fit -> QA."""
    import json as _json
    from gintools.anim_retarget import list_anim_library, run_retarget_anim
    from gintools.apply_penta_morphs import run_apply_penta_morphs
    from gintools.character_qa import audit_character_glb
    from gintools.penta_base import run_penta_base
    from gintools.penta_rig import run_penta_rig

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 2:
        return "error: usage: penta_char <female|male> | <out.glb> [| mode=regions|penta,custom_ref=<hunyuan.glb>,rig=1,clips=Idle_Loop;Walk_Loop;Sprint_Loop;Jump_Start;Sword_Attack,fit_strength=1.0,body_blend=0.95,torso_detail=0.0]"
    gender = parts[0].lower()
    if gender not in ("female", "male"):
        return f"error: penta_char gender must be 'female' or 'male' (got {parts[0]!r})"
    base_dir = Path(cwd) if cwd else Path.cwd()
    out_p = Path(parts[1]) if Path(parts[1]).is_absolute() else base_dir / parts[1]
    opts: dict[str, str] = {}
    if len(parts) >= 3:
        for kv in parts[2].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip().lower()] = v.strip()

    def _rp(val: str) -> Path:
        p = Path(val)
        return p if p.is_absolute() else base_dir / p

    custom_ref = _rp(opts["custom_ref"]) if opts.get("custom_ref") else None
    mode = opts.get("mode", "regions").lower()
    if mode not in ("regions", "penta"):
        mode = "regions"
    do_rig = opts.get("rig", "1").lower() not in ("0", "false", "no", "off")
    clips_raw = opts.get("clips", "Idle_Loop;Walk_Loop;Sprint_Loop;Jump_Start;Sword_Attack;Crouch_Fwd_Loop")
    clips = [c.strip() for c in clips_raw.replace(";", ",").split(",") if c.strip()]
    try:
        if on_progress:
            on_progress(f"penta_char:base({gender})")
        base_res = run_penta_base(
            out_p,
            gender=gender,
            custom_ref=custom_ref if mode == "penta" else None,
            fit_strength=float(opts.get("fit_strength", "1.0")),
            body_blend=float(opts.get("body_blend", "0.95")),
            torso_detail=float(opts.get("torso_detail", "0.0")),
            face_blend=float(opts.get("face_blend", "0.18")),
        )
        stats: dict[str, Any] = {"ok": True, "out": str(out_p), "gender": gender, "mode": mode, "base": base_res}
        if do_rig:
            if on_progress:
                on_progress("penta_char:rig")
            stats["rig"] = run_penta_rig(
                out_p,
                out_p,
                gender=gender,
                cape_bones=int(opts.get("cape_bones", "4")),
                hair_bones=int(opts.get("hair_bones", "3")),
            )
            if clips and opts.get("anim", "1").lower() not in ("0", "false", "no", "off"):
                ual_hit = next((x for x in list_anim_library() if "animationlibrary" in x["name"].lower() or "ual" in x["path"].lower()), None)
                if ual_hit:
                    if on_progress:
                        on_progress("penta_char:retarget_ual")
                    stats["retarget_anim"] = run_retarget_anim(out_p, ual_hit["path"], out_p, clips=clips, grip="none")
        if mode == "regions":
            if on_progress:
                on_progress("penta_char:regions")
            stats["regions"] = run_apply_penta_morphs(
                out_p,
                out_p,
                gender=gender,
                mode="regions",
                custom_ref=custom_ref,
                fit_strength=float(opts.get("fit_strength", "1.0")),
                body_blend=float(opts.get("body_blend", "0.90")),
                torso_detail=float(opts.get("torso_detail", "0.0")),
                face_blend=float(opts.get("face_blend", "0.0")),
            )
        stats["qa"] = audit_character_glb(out_p)
        return _json.dumps(stats)
    except Exception as exc:
        return f"error: penta_char failed: {exc}"


def native_live_view(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Fast zero-Blender 3D GLB snapshot via `gintools.cli_viewer` (textured/clay/wire + live morphs + anim frame)."""
    import json as _json
    from PIL import Image as _Image
    from gintools.cli_viewer import COLOR_PALETTES, load_glb_scene, render_frame

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if not parts:
        return "error: usage: live_view <model.glb> | <out.png> [| clip=Walk_Loop,time=0.35,yaw=24,pitch=6,morph=curvy:1.0,palette=original,mode=textured]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    in_p = Path(parts[0]) if Path(parts[0]).is_absolute() else base_dir / parts[0]
    if not in_p.is_file():
        return f"error: GLB not found: {in_p}"
    out_p = Path(parts[1]) if (len(parts) >= 2 and Path(parts[1]).is_absolute()) else (base_dir / parts[1] if len(parts) >= 2 else Path("/tmp/live_view.png"))
    opts: dict[str, str] = {}
    if len(parts) >= 3:
        for kv in parts[2].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip().lower()] = v.strip()
    try:
        if on_progress:
            on_progress(f"live_view:{in_p.name}")
        sc = load_glb_scene(in_p, max_tex_dim=1024)
        clip_idx = 0
        if opts.get("clip"):
            clip_idx = next((i for i, c in enumerate(sc.clips) if opts["clip"].lower() in c.name.lower()), 0)
        mw: dict[str, float] = {}
        if opts.get("morph"):
            for item in opts["morph"].replace(";", ",").split(","):
                if ":" in item:
                    k, v = item.split(":", 1)
                    mw[k.strip()] = float(v.strip())
        pal_rgb = dict(COLOR_PALETTES).get(opts.get("palette", "original").lower(), (1.0, 1.0, 1.0))
        rw, rh = int(opts.get("width", "640")), int(opts.get("height", "480"))
        from gintools.gpu_renderer import try_create_gpu_renderer

        gpu = try_create_gpu_renderer(sc, width=rw, height=rh)
        if gpu is not None:
            rgb = gpu.render(
                width=rw,
                height=rh,
                yaw_deg=float(opts.get("yaw", "22")),
                pitch_deg=float(opts.get("pitch", "6")),
                zoom=float(opts.get("zoom", "1.0")),
                clip_idx=clip_idx,
                t_sec=float(opts.get("time", "0.35")),
                morph_weights=mw,
                palette_rgb=pal_rgb,
                mode=opts.get("mode", "textured"),
            )
            backend_used = f"gpu:{gpu.gpu_name}"
            gpu.close()
        else:
            rgb = render_frame(
                sc,
                width=min(rw, 420),
                height=min(rh, 320),
                yaw_deg=float(opts.get("yaw", "22")),
                pitch_deg=float(opts.get("pitch", "6")),
                zoom=float(opts.get("zoom", "1.0")),
                clip_idx=clip_idx,
                t_sec=float(opts.get("time", "0.35")),
                morph_weights=mw,
                palette_rgb=pal_rgb,
                mode=opts.get("mode", "textured"),
            )
            backend_used = "cpu:numpy"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        _Image.fromarray(rgb).save(out_p)
        return _json.dumps({"ok": True, "backend": backend_used, "out": str(out_p), "meshes": len(sc.prims), "clips": [c.name for c in sc.clips], "morphs": sc.morph_names})
    except Exception as exc:
        return f"error: live_view failed: {exc}"


def native_char_qa(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Fast automated binary glTF QA audit (meshes, alphaModes, textures, <=4 bone weights, skull lock, ground Y, anims)."""
    import json as _json
    from gintools.character_qa import audit_character_glb

    target = (spec or "").strip().split("|", 1)[0].strip()
    if not target:
        return "error: usage: char_qa <character.glb>"
    base_dir = Path(cwd) if cwd else Path.cwd()
    p = Path(target) if Path(target).is_absolute() else base_dir / target
    if on_progress:
        on_progress(f"char_qa:{p.name}")
    return _json.dumps(audit_character_glb(p))


def native_studio_inspect(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """In-house GPU EGL / CPU 4-view contact sheet + QA audit (`inspect_3d <glb> [| <out.jpg>] [| preset=<p.json>,clip=walk,all_layers=0]`)."""
    import json as _json
    from gintools.studio_inspect import inspect_character_glb

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if not parts:
        return "error: usage: inspect_3d <character.glb> [| <out.jpg>] [| preset=<p.json>,clip=walk,all_layers=0]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    def _res(tok: str) -> Path:
        pp = Path(tok).expanduser()
        return pp if pp.is_absolute() else base_dir / pp

    glb_p = _res(parts[0])
    if not glb_p.is_file():
        return f"error: glb not found: {glb_p}"
    out_p = _res(parts[1]) if len(parts) > 1 and "=" not in parts[1] else Path(f"/tmp/inspect_{glb_p.stem}.jpg")
    opts_raw = parts[2] if len(parts) > 2 else (parts[1] if len(parts) > 1 and "=" in parts[1] else "")
    opts: dict[str, str] = {}
    for kv in opts_raw.split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            opts[k.strip().lower()] = v.strip()
    preset = None
    if opts.get("preset"):
        pp = _res(opts["preset"])
        if not pp.is_file():
            return f"error: preset not found: {pp}"
        preset = _json.loads(pp.read_text(encoding="utf-8"))
    clip_nm = opts.get("clip", "walk")
    all_layers = opts.get("all_layers", "0").lower() in ("1", "true", "yes")
    if on_progress:
        on_progress(f"inspect_3d:{glb_p.name}")
    rep = inspect_character_glb(glb_p, out_p, preset=preset, clip_name=clip_nm, all_layers=all_layers)
    aud = rep["audit"]
    return (
        f"[inspect_3d] {glb_p.name} ({rep['backend']}, {rep['elapsed_ms']}ms, "
        f"meshes={rep['visible_meshes']}, bones={aud.get('joints', 0)}, morphs={aud.get('morph_targets', 0)}, "
        f"grade={aud.get('grade')}, issues={len(aud.get('issues', []))}, warnings={len(aud.get('warnings', []))}) "
        f"| preview={rep['sheet']}"
    )


def native_studio_character(spec: str, *, cwd: str | None = None, on_progress: Callable[[str], None] | None = None) -> str:
    """Build a unified 53-bone animated Studio character GLB (`studio_char <male|female> | <out.glb> [| image=<ref.png>,custom_ref=<ref.glb>,strength=1.0]`)."""
    from gintools.studio_character import build_studio_character

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 2:
        return "error: usage: studio_char <male|female> | <out.glb> [| image=<ref.png>,custom_ref=<ref.glb>,strength=1.0]"
    gender = parts[0].lower()
    base_dir = Path(cwd) if cwd else Path.cwd()
    out_p = Path(parts[1]).expanduser()
    if not out_p.is_absolute():
        out_p = base_dir / out_p
    opts: dict[str, str] = {}
    if len(parts) > 2:
        for kv in parts[2].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip().lower()] = v.strip()
    img = opts.get("image") or None
    cref = opts.get("custom_ref") or None
    strength = float(opts.get("strength", "1.0"))
    if on_progress:
        on_progress(f"studio_char:{gender}->{out_p.name}")
    rep = build_studio_character(
        out_p,
        gender=gender,
        image_path=img,
        custom_ref=cref,
        custom_strength=strength,
    )
    aud = rep.get("audit", {})
    return (
        f"[studio_char] generated {out_p} (gender={gender}, grade={aud.get('grade', 'PASS')}, "
        f"meshes={aud.get('meshes', 0)}, bones={aud.get('joints', 0)}, morphs={aud.get('morph_targets', 0)})"
    )


def native_gen_world(
    spec: str,
    *,
    cwd: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """Generate a procedural 3D terrain/biome `.glb` (+ `.world.json` & optional aerial sheet) in <0.2s."""
    from gintools.world_gen import BIOMES, generate_world_glb

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if not parts:
        return (
            f"error: usage: gen_world <{'|'.join(sorted(BIOMES))}> [| <out.glb>] "
            f"[| seed=42,size=64,res=96,inspect=0]"
        )
    biome = parts[0].lower()
    if biome not in BIOMES:
        return f"error: unknown biome '{biome}' (choose: {', '.join(sorted(BIOMES))})"

    base_dir = Path(cwd) if cwd else Path.cwd()
    # Second segment may be an output path OR key=value options
    out_raw = ""
    opts_raw = ""
    if len(parts) == 2:
        if "=" in parts[1] and not parts[1].lower().endswith(".glb"):
            opts_raw = parts[1]
        else:
            out_raw = parts[1]
    elif len(parts) >= 3:
        out_raw = parts[1]
        opts_raw = parts[2]

    opts: dict[str, str] = {}
    if opts_raw:
        for kv in opts_raw.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip().lower()] = v.strip()

    seed = int(opts.get("seed", "42"))
    size_m = float(opts.get("size", opts.get("size_m", "64")))
    grid_res = int(opts.get("res", opts.get("grid_res", "96")))
    b_cnt = int(opts.get("buildings", "3"))
    want_inspect = opts.get("inspect", "0").lower() in ("1", "true", "yes", "on")

    if out_raw:
        out_p = Path(out_raw).expanduser()
        if not out_p.is_absolute():
            out_p = base_dir / out_p
    else:
        out_p = base_dir / f"world_{biome}_{seed}.glb"

    if on_progress:
        on_progress(f"gen_world:{biome}->{out_p.name}")
    rep = generate_world_glb(out_p, biome=biome, seed=seed, size_m=size_m, grid_res=grid_res, building_count=b_cnt)
    line = (
        f"[gen_world] generated {out_p} (biome={biome}, seed={seed}, size={size_m:.0f}m, "
        f"tris={rep['triangles']}, buildings={rep.get('buildings', 0)}, trees={rep['trees']}, rocks={rep['rocks']}, "
        f"ruins={rep['ruins']}, {rep['elapsed_ms']}ms)"
    )
    if want_inspect:
        from gintools.world_inspect import inspect_world_glb

        sheet_p = out_p.with_name(f"{out_p.stem}_sheet.jpg")
        srep = inspect_world_glb(out_p, sheet_p)
        line += f" | preview={srep['sheet']}"
    return line


def native_scene_compose(
    spec: str,
    *,
    cwd: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """Compose a world `.glb` + grounded actor `.glb`s into one `.glb` (+ optional Director's Sheet)."""
    from gintools.scene_compose import _parse_actor_arg, compose_scene_glb

    parts = [p.strip() for p in (spec or "").split("|") if p.strip()]
    if len(parts) < 2:
        return "error: usage: scene_compose <world.glb> | <actor1.glb>[@x,z][@yaw=deg][@scale=s][; <actor2.glb>...] [| <out.glb>] [| inspect=1]"
    base_dir = Path(cwd) if cwd else Path.cwd()
    world_p = Path(parts[0]).expanduser()
    if not world_p.is_absolute():
        world_p = base_dir / world_p

    placements: list[dict[str, Any]] = []
    for raw_a in parts[1].split(";"):
        tok = raw_a.strip()
        if not tok:
            continue
        p_spec = _parse_actor_arg(tok)
        ap = Path(p_spec["glb"]).expanduser()
        if not ap.is_absolute():
            ap = base_dir / ap
        p_spec["glb"] = str(ap)
        placements.append(p_spec)
    if not placements:
        return "error: no actors specified for scene_compose"

    out_raw = ""
    opts_raw = ""
    if len(parts) == 3:
        if "=" in parts[2] and not parts[2].lower().endswith(".glb"):
            opts_raw = parts[2]
        else:
            out_raw = parts[2]
    elif len(parts) >= 4:
        out_raw = parts[2]
        opts_raw = parts[3]

    opts: dict[str, str] = {}
    if opts_raw:
        for kv in opts_raw.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                opts[k.strip().lower()] = v.strip()
    want_inspect = opts.get("inspect", "0").lower() in ("1", "true", "yes", "on")

    if out_raw:
        out_p = Path(out_raw).expanduser()
        if not out_p.is_absolute():
            out_p = base_dir / out_p
    else:
        out_p = base_dir / f"{world_p.stem}_scene.glb"

    if on_progress:
        on_progress(f"scene_compose:{len(placements)}->{out_p.name}")
    rep = compose_scene_glb(world_p, placements, out_p)
    line = (
        f"[scene_compose] generated {out_p} (actors={len(rep['actors'])}, "
        f"skins={rep['total_skins']}, anims={rep['total_animations']}, "
        f"biome={rep.get('biome') or 'custom'}, {rep['elapsed_ms']}ms)"
    )
    if want_inspect:
        from gintools.world_inspect import inspect_world_glb

        sheet_p = out_p.with_name(f"{out_p.stem}_sheet.jpg")
        srep = inspect_world_glb(out_p, sheet_p)
        line += f" | preview={srep['sheet']}"
    return line


def dispatch_native_asset(
    text: str,
    *,
    cwd: str | None = None,
    server_manager: Any = None,
    state: Any = None,
    on_progress: Callable[[str], None] | None = None,
    online_mode: str | None = None,
    require_vpn: str | None = None,
) -> str | None:
    """Execute [tool] gen_img / [tool] gen_3d / [tool] graft_glb / [tool] assemble_glb / [tool] anim_glb / [tool] snap / [tool] preview."""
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
    if low == "[tool] decimate_glb":
        return "error: usage: decimate_glb <in.glb> | <ratio 0-1 or low|mid|high> [| out.glb] [| planar]"
    if low.startswith("[tool] decimate_glb "):
        from engine.mesh_ops import native_decimate_glb

        return native_decimate_glb(stripped[20:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] sculpt_glb":
        return "error: usage: sculpt_glb <in.glb> | smooth=0.5,iterations=3,crease_angle=0.7 [| out.glb]"
    if low.startswith("[tool] sculpt_glb "):
        from engine.mesh_ops import native_sculpt_glb

        return native_sculpt_glb(stripped[18:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] build_character":
        return "error: usage: build_character <body.glb> | <out.glb> | style=short_crop,hair_color=raven,skin=peach,eye=hazel,garment=navy,garment_style=shirt_pants"
    if low.startswith("[tool] build_character "):
        return native_build_character(stripped[23:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] asset_search":
        return native_asset_search("", cwd=cwd, on_progress=on_progress)
    if low.startswith("[tool] asset_search "):
        return native_asset_search(stripped[20:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] cloth_mod":
        return "error: usage: cloth_mod <in.glb> | <layer_name> | <relax|inflate|shrinkwrap|tuck|drape|mask_under|transfer_weights|folds|flare|cinch|billow> [| <out.glb>]"
    if low.startswith("[tool] cloth_mod "):
        return native_cloth_mod(stripped[17:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] hybrid_outfit":
        return "error: usage: hybrid_outfit <sculpted_outfit.glb> | <mpfb_hero.glb> | <out.glb> [| swap_hands=1,head_scale=0.99]"
    if low.startswith("[tool] hybrid_outfit "):
        return native_hybrid_outfit(stripped[21:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] attach_part":
        return "error: usage: attach_part <hero_rigged.glb> | <bone_name> | <part.glb|obj|stl> [| <out.glb>] [| scale=1,offset=0,0,0,rot=0,0,0,align=auto]"
    if low.startswith("[tool] attach_part "):
        return native_attach_part(stripped[19:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] rig_anim":
        return "error: usage: rig_anim <rigged.glb> | <idle_breathe,walk_cycle,combat_ready,head_look,wave,rom_test> [| <out.glb>] [| fps=24]"
    if low.startswith("[tool] rig_anim "):
        return native_rig_anim(stripped[16:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] modular_rig":
        return "error: usage: modular_rig <modular.glb> | <rigged_donor.glb> | <out.glb> [| cape_bones=4,pin_top=0.12]"
    if low.startswith("[tool] modular_rig "):
        return native_modular_rig(stripped[19:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] cape_rig":
        return "error: usage: cape_rig <rigged.glb> [| <layer=auto>] [| <out.glb>] [| bones=4,pin_top=0.12]"
    if low.startswith("[tool] cape_rig "):
        return native_cape_rig(stripped[16:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] retarget_anim":
        return "error: usage: retarget_anim <target_rigged.glb> | <source_anim.glb|fbx|bvh|alias|list> [| clips=all] [| <out.glb>] [| grip=auto,fps=24]"
    if low.startswith("[tool] retarget_anim "):
        return native_retarget_anim(stripped[21:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] penta_char":
        return "error: usage: penta_char <female|male> | <out.glb> [| custom_ref=<hunyuan.glb>,rig=1,clips=Idle_Loop;Walk_Loop;Sprint_Loop;Jump_Start;Sword_Attack,fit_strength=1.0,body_blend=0.95,torso_detail=0.0]"
    if low.startswith("[tool] penta_char "):
        return native_penta_char(stripped[18:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] live_view":
        return "error: usage: live_view <model.glb> | <out.png> [| clip=Walk_Loop,time=0.35,yaw=24,morph=curvy:1.0,palette=original,mode=textured]"
    if low.startswith("[tool] live_view "):
        return native_live_view(stripped[17:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] char_qa":
        return "error: usage: char_qa <character.glb>"
    if low.startswith("[tool] char_qa "):
        return native_char_qa(stripped[15:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] inspect_3d":
        return "error: usage: inspect_3d <character.glb> [| <out.jpg>] [| preset=<p.json>,clip=walk,all_layers=0]"
    if low.startswith("[tool] inspect_3d "):
        return native_studio_inspect(stripped[18:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] studio_char":
        return "error: usage: studio_char <male|female> | <out.glb> [| image=<ref.png>,custom_ref=<ref.glb>,strength=1.0]"
    if low.startswith("[tool] studio_char "):
        return native_studio_character(stripped[19:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] gen_world":
        return "error: usage: gen_world <island|alpine|temperate|desert|volcanic|forest|cyber> [| <out.glb>] [| seed=42,size=64,res=96,inspect=0]"
    if low.startswith("[tool] gen_world "):
        return native_gen_world(stripped[17:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] scene_compose":
        return "error: usage: scene_compose <world.glb> | <actor1.glb>[@x,z][@yaw=deg][@scale=s][; <actor2.glb>...] [| <out.glb>] [| inspect=1]"
    if low.startswith("[tool] scene_compose "):
        return native_scene_compose(stripped[21:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] assemble_glb":
        return "error: usage: assemble_glb <base.glb> | <out.glb> | <socket>:<part.glb>[@scale][@x,y,z]"
    if low.startswith("[tool] assemble_glb "):
        return native_assemble_glb(stripped[20:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] graft_glb":
        return "error: usage: graft_glb <full_base.glb> | <out.glb> | <head|hand_l|hand_r|foot_l|foot_r>:<part.glb>"
    if low.startswith("[tool] graft_glb "):
        from engine.mesh_graft import native_graft_glb

        return native_graft_glb(stripped[17:].strip(), cwd=cwd, on_progress=on_progress)
    if low == "[tool] gen_img":
        return "error: usage: gen_img <prompt> | <out.png> [| WxH]"
    if low.startswith("[tool] gen_img "):
        return native_gen_img(
            stripped[15:].strip(),
            cwd=cwd,
            server_manager=server_manager,
            state=state,
            on_progress=on_progress,
            online_mode=online_mode,
            require_vpn=require_vpn,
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
            online_mode=online_mode,
            require_vpn=require_vpn,
        )
    return None
