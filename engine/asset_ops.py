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
        "refs_dir": "",
        "multiref": False,
        "repose": False,
        "split": False,
        "split_mode": "full",
        "graft": False,
        "graft_slots": [],
        "preset": "",
        "hair": "",
        "rig": True,
        "stitch": None,
        "face_focus": False,
        "hand_focus": None,
        "reuse_refs": False,
        "parts": "",
        "model": "",
        "preview": "",
        "engine": "",
        "anim": "",
        "mode": "",
        "pose": "",
        "faces": 0,
        "octree": 0,
        "hq": False,
        "draft": False,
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
            elif low_extra.startswith("refs:") or low_extra.startswith("refdir:") or low_extra.startswith("refs_dir:"):
                opts["refs_dir"] = extra.split(":", 1)[1].strip()
            elif low_extra in ("multiref", "mv", "turnaround"):
                opts["multiref"] = True
            elif low_extra in ("repose", "fixpose"):
                opts["repose"] = True
            elif low_extra in ("human", "character", "mpfb", "rigged"):
                opts["preset"] = "human"
            elif low_extra in ("hero", "hero-hq"):
                opts["preset"] = "hero"
                opts["hq"] = True
                opts["face_focus"] = True
                opts["hand_focus"] = True
                if not opts["octree"]:
                    opts["octree"] = 480
                if not opts["faces"]:
                    opts["faces"] = 70000
            elif low_extra in ("hero+hands", "hero-hands", "herohands"):
                opts["preset"] = "hero+hands"
                opts["hq"] = True
                opts["graft"] = True
                opts["graft_slots"] = ["hand_l", "hand_r"]
                opts["face_focus"] = True
                opts["hand_focus"] = True
                if not opts["octree"]:
                    opts["octree"] = 480
                if not opts["faces"]:
                    opts["faces"] = 70000
            elif low_extra in ("prop", "object", "item"):
                opts["preset"] = "prop"
                opts["hq"] = True
                opts["face_focus"] = False
                opts["hand_focus"] = False
                if not opts["octree"]:
                    opts["octree"] = 448
                if not opts["faces"]:
                    opts["faces"] = 50000
            elif low_extra.startswith("hair:"):
                opts["hair"] = extra.split(":", 1)[1].strip()
            elif low_extra in ("no-rig", "norig"):
                opts["rig"] = False
            elif low_extra in ("split", "modular", "divide", "split:full", "split:deep", "divide:deep"):
                opts["split"] = True
                opts["split_mode"] = "full"
            elif low_extra in ("split:fast", "divide:fast", "modular:fast"):
                opts["split"] = True
                opts["split_mode"] = "fast"
            elif low_extra == "graft" or low_extra.startswith("graft:"):
                opts["graft"] = True
                raw_slots = extra.split(":", 1)[1].strip() if ":" in extra else "head"
                expanded: list[str] = []
                for tok in (t.strip().lower() for t in raw_slots.split(",") if t.strip()):
                    if tok == "hands":
                        expanded.extend(["hand_l", "hand_r"])
                    elif tok == "feet":
                        expanded.extend(["foot_l", "foot_r"])
                    elif tok == "all":
                        expanded.extend(["head", "hand_l", "hand_r", "foot_l", "foot_r"])
                    else:
                        expanded.append(tok)
                opts["graft_slots"] = list(dict.fromkeys(expanded)) or ["head"]
            elif low_extra in ("stitch", "unify", "merge"):
                opts["stitch"] = True
            elif low_extra in ("no-stitch", "nostitch", "keep-parts", "separate"):
                opts["stitch"] = False
            elif low_extra in ("face-focus", "face_focus", "facefocus"):
                opts["face_focus"] = True
            elif low_extra in ("hand-focus", "hand_focus", "handfocus"):
                opts["hand_focus"] = True
            elif low_extra in ("no-hand-focus", "no_hand_focus", "nohandfocus"):
                opts["hand_focus"] = False
            elif low_extra in ("reuse-refs", "reuse_refs", "cache-refs", "cacherefs"):
                opts["reuse_refs"] = True
            elif low_extra.startswith("parts:"):
                opts["parts"] = extra.split(":", 1)[1].strip()
            elif low_extra.startswith("model:"):
                opts["model"] = extra.split(":", 1)[1].strip()
            elif low_extra.startswith("preview:"):
                opts["preview"] = extra.split(":", 1)[1].strip()
            elif low_extra.startswith("engine:"):
                opts["engine"] = extra.split(":", 1)[1].strip().lower()
            elif low_extra.startswith("anim:") or low_extra.startswith("animate:"):
                opts["anim"] = extra.split(":", 1)[1].strip().lower()
            elif low_extra.startswith("pose:"):
                opts["pose"] = extra.split(":", 1)[1].strip().lower()
            elif low_extra.startswith("faces:"):
                try:
                    opts["faces"] = max(4000, min(200000, int(extra.split(":", 1)[1].strip())))
                except ValueError:
                    pass
            elif low_extra.startswith("octree:"):
                try:
                    opts["octree"] = max(256, min(512, int(extra.split(":", 1)[1].strip())))
                except ValueError:
                    pass
            elif low_extra in ("hq", "detail", "high"):
                opts["hq"] = True
            elif low_extra in ("draft", "fast", "low"):
                opts["draft"] = True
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


def _clean_isolated_alpha_components(
    img_path: Path,
    *,
    keep_largest_only: bool = True,
    min_ratio: float = 0.25,
) -> bool:
    """Drop small detached alpha islands (e.g. chest hair fragments on a head cutout) cleanly."""
    if not img_path.is_file():
        return False
    try:
        from collections import deque
        from PIL import Image

        with Image.open(img_path) as raw_im:
            if raw_im.mode != "RGBA":
                return False
            im = raw_im.copy()
        w, h = im.size
        alpha = im.getchannel("A")
        ext = alpha.getextrema()
        if not ext or ext[0] >= 240:
            return False

        gw, gh = min(128, max(16, w)), min(128, max(16, h))
        small = alpha.resize((gw, gh), Image.Resampling.BILINEAR)
        px = small.load()
        comp_id = [[-1] * gw for _ in range(gh)]
        comp_sizes: list[int] = []
        for y0 in range(gh):
            for x0 in range(gw):
                if px[x0, y0] <= 20 or comp_id[y0][x0] != -1:
                    continue
                cid = len(comp_sizes)
                q: deque[tuple[int, int]] = deque([(x0, y0)])
                comp_id[y0][x0] = cid
                sz = 0
                while q:
                    cx, cy = q.popleft()
                    sz += 1
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if 0 <= nx < gw and 0 <= ny < gh and comp_id[ny][nx] == -1 and px[nx, ny] > 20:
                            comp_id[ny][nx] = cid
                            q.append((nx, ny))
                comp_sizes.append(sz)

        if len(comp_sizes) <= 1:
            return False
        max_sz = max(comp_sizes)
        if keep_largest_only:
            keep = {comp_sizes.index(max_sz)}
        else:
            keep = {i for i, sz in enumerate(comp_sizes) if sz >= max_sz * min_ratio}
        if len(keep) == len(comp_sizes):
            return False

        mask_small = Image.new("L", (gw, gh), 0)
        mp = mask_small.load()
        for y0 in range(gh):
            for x0 in range(gw):
                cid = comp_id[y0][x0]
                if cid in keep:
                    mp[x0, y0] = 255
        mask_full = mask_small.resize((w, h), Image.Resampling.BILINEAR)
        r_ch, g_ch, b_ch, a_ch = im.split()
        a_bytes = a_ch.tobytes()
        m_bytes = mask_full.tobytes()
        new_a = bytes(a_bytes[i] if m_bytes[i] >= 96 else 0 for i in range(len(a_bytes)))
        out_im = Image.merge("RGBA", (r_ch, g_ch, b_ch, Image.frombytes("L", (w, h), new_a)))
        tmp = img_path.with_suffix(".clean.png")
        out_im.save(tmp, format="PNG")
        tmp.replace(img_path)
        return True
    except Exception:
        return False


def _crop_upper_bust_ref(src_path: Path, out_path: Path) -> bool:
    """Create a tight upper head/neck crop from a full-body concept image as an offline/fallback bust ref."""
    try:
        from PIL import Image

        with Image.open(src_path) as raw_im:
            if raw_im.mode == "RGBA":
                alpha = raw_im.getchannel("A")
                bbox = alpha.getbbox() or (0, 0, raw_im.width, raw_im.height)
                rgb = Image.new("RGB", raw_im.size, (235, 235, 235))
                rgb.paste(raw_im, mask=alpha)
            else:
                rgb = raw_im.convert("RGB")
                bbox = (0, 0, rgb.width, rgb.height)
            x0, y0, x1, y1 = bbox
            bw = max(16, x1 - x0)
            bh = max(16, y1 - y0)
            side = max(int(round(bh * 0.34)), int(round(bw * 0.45)), 64)
            cx = (x0 + x1) // 2
            left = max(0, min(rgb.width - side, cx - side // 2))
            top = max(0, min(rgb.height - side, y0 - int(round(side * 0.04))))
            right = min(rgb.width, left + side)
            bottom = min(rgb.height, top + side)
            cropped = rgb.crop((left, top, right, bottom)).resize((1024, 1024), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path, format="PNG")
            return out_path.is_file()
    except Exception:
        return False


def _crop_extremity_ref(src_path: Path, out_path: Path, slot: str) -> bool:
    """Create a tight square crop around head/hand/foot foreground zones as an extremity reference."""
    if slot == "head":
        return _crop_upper_bust_ref(src_path, out_path)
    try:
        from PIL import Image

        with Image.open(src_path) as raw_im:
            if raw_im.mode == "RGBA":
                alpha = raw_im.getchannel("A")
                bbox = alpha.getbbox() or (0, 0, raw_im.width, raw_im.height)
                rgb = Image.new("RGB", raw_im.size, (235, 235, 235))
                rgb.paste(raw_im, mask=alpha)
            else:
                rgb = raw_im.convert("RGB")
                bbox = (0, 0, rgb.width, rgb.height)
            x0, y0, x1, y1 = bbox
            bw = max(16, x1 - x0)
            bh = max(16, y1 - y0)
            anchors = {
                "hand_l": (0.90, 0.34, 0.24),
                "hand_r": (0.10, 0.34, 0.24),
                "foot_l": (0.60, 0.92, 0.22),
                "foot_r": (0.40, 0.92, 0.22),
            }
            u_f, v_f, box_f = anchors.get(slot, (0.5, 0.16, 0.30))
            side = max(64, int(round(max(bw, bh) * box_f)))
            cx = int(round(x0 + u_f * bw))
            cy = int(round(y0 + v_f * bh))
            left = max(0, min(rgb.width - side, cx - side // 2))
            top = max(0, min(rgb.height - side, cy - side // 2))
            right = min(rgb.width, left + side)
            bottom = min(rgb.height, top + side)
            cropped = rgb.crop((left, top, right, bottom)).resize((1024, 1024), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path, format="PNG")
            return out_path.is_file()
    except Exception:
        return False


def _extract_foreground_bbox(img_path: Path) -> tuple[float, float, float, float] | None:
    """Return normalized (x0, y0, x1, y1) foreground bounding box in [0, 1] image coordinates."""
    try:
        from PIL import Image, ImageChops

        with Image.open(img_path) as raw_im:
            w, h = raw_im.size
            if w <= 0 or h <= 0:
                return None
            bbox: tuple[int, int, int, int] | None = None
            if raw_im.mode == "RGBA":
                alpha = raw_im.getchannel("A")
                min_a, _max_a = alpha.getextrema()
                if min_a < 245:
                    bbox = alpha.point(lambda a: 255 if a > 32 else 0).getbbox()
            if bbox is None:
                rgb = raw_im.convert("RGB")
                corners = [
                    rgb.getpixel((0, 0)),
                    rgb.getpixel((w - 1, 0)),
                    rgb.getpixel((0, h - 1)),
                    rgb.getpixel((w - 1, h - 1)),
                ]
                bg_r = sorted(int(c[0]) for c in corners)[1]
                bg_g = sorted(int(c[1]) for c in corners)[1]
                bg_b = sorted(int(c[2]) for c in corners)[1]
                bg_im = Image.new("RGB", (w, h), (bg_r, bg_g, bg_b))
                diff = ImageChops.difference(rgb, bg_im).convert("L")
                bbox = diff.point(lambda p: 255 if p > 12 else 0).getbbox()
            if not bbox:
                return None
            x0, y0, x1, y1 = bbox
            if x1 <= x0 or y1 <= y0:
                return None
            return (x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h))
    except Exception:
        return None


def _to_relative_bbox(
    part_box: tuple[float, float, float, float] | None,
    full_box: tuple[float, float, float, float] | None,
) -> list[float] | None:
    """Convert normalized image bbox (x0, y0, x1, y1) into full-body relative [cx, z0, z1, w, h]."""
    if not part_box or not full_box:
        return None
    x0, y0, x1, y1 = part_box
    fx0, fy0, fx1, fy1 = full_box
    fw = max(1e-4, fx1 - fx0)
    fh = max(1e-4, fy1 - fy0)
    cx_rel = ((x0 + x1) * 0.5 - fx0) / fw
    z0_rel = (fy1 - y1) / fh
    z1_rel = (fy1 - y0) / fh
    w_rel = max(1e-4, (x1 - x0) / fw)
    h_rel = max(1e-4, (y1 - y0) / fh)
    return [round(cx_rel, 5), round(z0_rel, 5), round(z1_rel, 5), round(w_rel, 5), round(h_rel, 5)]


def _bbox_is_sane(
    rel_box: list[float] | None,
    *,
    min_w: float = 0.04,
    min_h: float = 0.04,
    max_w: float = 1.05,
    max_h: float = 0.96,
    min_z0: float = -0.05,
    max_z1: float = 1.05,
    min_cx: float = 0.0,
    max_cx: float = 1.0,
) -> bool:
    """Verify an isolated part bounding box is neither empty noise nor an uncropped full body."""
    if not rel_box or len(rel_box) != 5:
        return False
    cx, z0, z1, w, h = rel_box
    return (
        min_w <= w <= max_w
        and min_h <= h <= max_h
        and z0 >= min_z0
        and z1 <= max_z1
        and min_cx <= cx <= max_cx
    )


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


_HUMANOID_RE = re.compile(
    r"\b(?:humanoid|character|person|human|mannequin|warrior|knight|soldier|wizard|mage|robot|"
    r"android|cyborg|avatar|hero|heroine|villain|elf|dwarf|orc|goblin|npc|astronaut|ninja|samurai|"
    r"mech|biped|paladin|assassin|archer|monk|king|queen|witch|girl|boy|man|woman|lady|female|male|"
    r"goddess|princess|sorceress|barbarian)\b",
    re.IGNORECASE,
)


def is_humanoid_prompt(prompt: str) -> bool:
    """Return True when the prompt describes a humanoid/character requiring A-pose framing."""
    return bool(_HUMANOID_RE.search(prompt or ""))


def _format_concept_prompt(prompt: str, *, pose: str = "", view: str = "") -> str:
    """Condition 3D concept image prompts for clean isolation while respecting any user art style."""
    clean = (prompt or "").strip()
    low = clean.lower()
    if not view and any(k in low for k in ("white background", "plain background", "isolated object", "studio lighting")):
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
    has_style = any(cue in low for cue in style_cues)
    is_char = is_humanoid_prompt(clean)
    wants_pose = pose in ("a", "t", "a-pose", "t-pose") or (
        is_char and not any(v in low for v in ("three-quarter", "3/4", "bust", "portrait", "headshot"))
    )
    if wants_pose:
        use_t_pose = pose in ("t", "t-pose") or "t-pose" in low or "t pose" in low
        pose_head = (
            "Orthographic full-body T-pose, arms straight out horizontally in a wide T shape, open hands with separated fingers"
            if use_t_pose
            else "Orthographic full-body symmetrical A-pose, arms angled cleanly away from torso, open hands with separated fingers"
        )
        v_norm = view.strip().lower()
        view_desc = (
            "strict left side profile view facing left"
            if v_norm in ("side", "side_left")
            else (
                "strict right side profile view facing right"
                if v_norm == "side_right"
                else (
                    "strict rear back view facing straight away from camera"
                    if v_norm == "back"
                    else "strict front view facing camera"
                )
            )
        )
        style_desc = "matching the requested art style" if has_style else "crisp PBR surface detail with distinct materials and garments"
        return (
            f"{pose_head}, {view_desc}, standing upright head-to-toe inside frame with legs shoulder-width apart: "
            f"{clean}, clear symmetrical anatomy and detail, {style_desc}, plain solid light gray studio background, "
            "flat shadowless diffuse lighting, non-glossy matte albedo finish, no specular highlights, no cropping, no text"
        )
    v_norm = view.strip().lower()
    if v_norm in ("front", "side", "side_left", "side_right", "back"):
        view_txt = {
            "front": "strict front orthographic view",
            "side": "strict left side profile view",
            "side_left": "strict left side profile view",
            "side_right": "strict right side profile view",
            "back": "strict rear back view",
        }[v_norm]
        style_txt = "matching the requested art style" if has_style else "crisp PBR surface detail with distinct materials"
        return (
            f"{view_txt}, single isolated 3D object: {clean}, {style_txt}, "
            "plain solid white background, flat shadowless diffuse lighting, no text"
        )
    if has_style:
        return (
            f"{clean}, single isolated 3D object matching the requested art style, clean silhouette, "
            "centered three-quarter view, plain solid white background, soft even studio lighting, no text"
        )
    return (
        f"{clean}, single isolated game-ready 3D asset, clean silhouette, crisp PBR surface detail "
        "with distinct materials, centered three-quarter view, plain solid white background, soft even studio lighting, no text"
    )


def _score_humanoid_pose_image(img_path: Path, *, pose: str = "") -> tuple[bool, float, str]:
    """Score whether a generated humanoid concept image has unclipped standing T/A-pose silhouette."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return True, 1.0, "no-pil"
    if not img_path.is_file():
        return False, 0.0, "missing"
    try:
        im = Image.open(img_path).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32)
    except Exception:
        return True, 1.0, "unreadable"

    h, w = arr.shape[:2]
    if h < 32 or w < 32:
        return False, 0.0, "too-small"

    alpha = arr[..., 3]
    if alpha.min() < 240:
        fg = alpha > 24
    else:
        rgb = arr[..., :3]
        corners = np.concatenate(
            [
                rgb[: max(4, h // 20), : max(4, w // 20)].reshape(-1, 3),
                rgb[: max(4, h // 20), -max(4, w // 20) :].reshape(-1, 3),
                rgb[-max(4, h // 20) :, : max(4, w // 20)].reshape(-1, 3),
                rgb[-max(4, h // 20) :, -max(4, w // 20) :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(corners, axis=0)
        dist = np.linalg.norm(rgb - bg_med, axis=-1)
        fg = dist > 22.0

    ys, xs = np.where(fg)
    if ys.size < (h * w * 0.01):
        return False, 0.0, "empty-foreground"
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    subj_h = max(1, y1 - y0)
    subj_w = max(1, x1 - x0)

    # Upper-body horizontal span (shoulder/arm region ~18%..44% down from head top)
    band_y0 = y0 + int(subj_h * 0.18)
    band_y1 = max(band_y0 + 1, y0 + int(subj_h * 0.44))
    _bys, bxs = np.where(fg[band_y0:band_y1, :])
    if bxs.size == 0:
        return False, 0.0, "no-upper-body"
    arm_span = int(bxs.max()) - int(bxs.min()) + 1
    span_ratio = float(arm_span) / float(subj_h)

    want_t = pose in ("t", "t-pose")
    min_span = 0.62 if want_t else 0.46
    # Penalize extreme edge clipping at top/bottom or collapsed arms
    clipped_top_bottom = (y0 <= 1) or (y1 >= h - 1)
    upright = subj_h >= int(subj_w * 0.80)
    ok = (span_ratio >= min_span) and upright and not clipped_top_bottom
    score = span_ratio - (0.35 if clipped_top_bottom else 0.0) - (0.25 if not upright else 0.0)
    reason = f"span={span_ratio:.2f}" + (" clipped" if clipped_top_bottom else "") + ("" if upright else " crouched")
    return ok, score, reason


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


def _resolve_refs_dir_images(refs_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if not refs_dir.is_dir():
        return []
    files = [p for p in refs_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: (0 if "front" in p.stem.lower() else (1 if "side" in p.stem.lower() else (2 if "back" in p.stem.lower() else 3)), p.name.lower()))
    return files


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
            from engine.character_base import build_mpfb_base, finalize_rigged_character, mpfb_is_available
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

            # 1) Prepare front concept reference image
            ref_img_str = opts["image"]
            concept_note = ""
            if ref_img_str:
                src_ref = resolve_cwd_path(ref_img_str, cwd)
                if not src_ref.is_file():
                    return f"error: reference image not found: {src_ref}{vram_note}"
                ref_img_str = str(src_ref)
            else:
                concept_path = human_dir / "00_concept.png"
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

            # 2) Build clean all-quad 53-bone rigged MPFB2 base mesh (0 GB VRAM, <1s)
            _notify(on_progress, "human:mpfb_base")
            ok_base, base_info = build_mpfb_base(
                out_blend=base_blend,
                out_paint_obj=paint_obj,
                prompt=prompt,
                pose=str(opts.get("pose") or "a"),
                subdivide=0 if opts.get("draft") else 1,
                rig=bool(opts.get("rig", True)),
                blender_bin=blender_bin,
            )
            if not ok_base:
                return f"error: MPFB2 base generation failed: {base_info}{vram_note}"

            # 3) Paint AI PBR textures directly onto MPFB2's anatomical UVMap (skips hy3dshape!)
            _notify(on_progress, "human:paint")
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
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
            except subprocess.TimeoutExpired:
                return f"error: human paint stage timed out after 600s{vram_note}"
            except OSError as exc:
                return f"error: failed running GIN_3D_CMD for human paint: {exc}{vram_note}"
            if proc.returncode != 0 or not maps_dir.is_dir():
                err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
                return f"error: human paint stage failed: {err}{vram_note}"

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
            prev_txt = (
                f" | preview={preview_path} (inspect with [tool] see {preview_path})"
                if preview_path.is_file()
                else ""
            )
            hair_note = " | +hair" if hair_path is not None else ""
            rig_note = " | rigged(53b)" if opts.get("rig", True) else ""
            return (
                f"[3d] generated {out_path} ({out_path.stat().st_size}B | preset=human{rig_note}{hair_note})"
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
