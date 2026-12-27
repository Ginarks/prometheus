"""Pure parsing, prompt conditioning, alpha/bbox cropping, and pose-scoring helpers for asset ops."""

from __future__ import annotations

from pathlib import Path
import math
import os
import re
import shlex
import time
from typing import Any

from engine.fs_ops import resolve_cwd_path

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

def _resolve_refs_dir_images(refs_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if not refs_dir.is_dir():
        return []
    files = [p for p in refs_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: (0 if "front" in p.stem.lower() else (1 if "side" in p.stem.lower() else (2 if "back" in p.stem.lower() else 3)), p.name.lower()))
    return files
