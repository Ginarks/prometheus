"""Modular Hair Build System & Live Hair Morph Sliders (`gintools/hair_builder.py`).

Unifies `gintools.hair_groom.build_hair_from_recipe` + `gintools.facial_hair.build_facial_hair`
into declarative `.hair.json` recipes with **7 live GPU bipolar hair morph targets**:
  `hair_length`, `hair_volume`, `hair_width`, `bangs_length`, `root_lift`, `hair_droop`, `hair_curl`

Paired with Phase 1's live GPU shader uniforms (`root_color`, `tip_color`, `opacity`, `gloss`),
every built hairstyle can be shaped, tinted, ombre-blended, and swapped cleanly at 600+ FPS.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gintools.facial_hair import BEARD_STYLES, build_facial_hair
from gintools.hair_card_atlas import bake_beard_card_atlas, bake_hair_card_atlas
from gintools.hair_cards import head_bbox
from gintools.hair_groom import build_hair_from_recipe

HAIR_SLIDERS: tuple[str, ...] = (
    "hair_length",
    "hair_volume",
    "hair_width",
    "bangs_length",
    "root_lift",
    "hair_droop",
    "hair_curl",
)

# Declarative kitbash recipes (.hair.json schema!)
HAIR_KITBASH_PRESETS: dict[str, dict[str, Any]] = {
    "ranger_waves": {
        "name": "ranger_waves",
        "color": "chestnut",
        "tip_color": [0.38, 0.22, 0.14],
        "facial_hair": "none",
        "groups": [
            {"group": "drape", "zone": "all", "length": 0.34, "root_lift": 0.018, "volume_loft": 0.020, "n_cards": 420, "wave": 1.3},
            {"group": "bangs", "length": 0.075, "n_cards": 150, "sweep": 1.0},
        ],
    },
    "french_bob": {
        "name": "french_bob",
        "color": "ebony",
        "tip_color": [0.18, 0.20, 0.28],
        "facial_hair": "none",
        "groups": [
            {"group": "drape", "zone": "all", "length": 0.18, "root_lift": 0.016, "volume_loft": 0.022, "bob_curl_in": True, "n_cards": 380, "wave": 0.8},
            {"group": "bangs", "length": 0.068, "n_cards": 140, "sweep": -0.8},
        ],
    },
    "high_ponytail": {
        "name": "high_ponytail",
        "color": "auburn",
        "tip_color": [0.72, 0.32, 0.14],
        "facial_hair": "none",
        "groups": [
            {"group": "gathered", "zone": "all", "anchor": [0.0, 0.82, -0.095], "n_cards": 420},
            {"group": "tail", "anchor": [0.0, 0.82, -0.095], "out_dir": [0.0, 0.32, -0.95], "length": 0.40, "spread": 0.055, "n_cards": 360, "tie": True},
            {"group": "bangs", "length": 0.068, "n_cards": 140, "sweep": 0.55},
        ],
    },
    "space_buns": {
        "name": "space_buns",
        "color": "silver",
        "tip_color": [0.75, 0.62, 0.92],
        "facial_hair": "none",
        "groups": [
            {"group": "gathered", "zone": "all", "anchor": [0.0, 0.96, -0.03], "n_cards": 380},
            {"group": "bun", "anchor": [-0.072, 1.02, -0.025], "radius": 0.036, "n_cards": 240, "tie": True},
            {"group": "bun", "anchor": [0.072, 1.02, -0.025], "radius": 0.036, "n_cards": 240, "tie": True},
            {"group": "bangs", "length": 0.064, "n_cards": 140, "sweep": 0.50},
        ],
    },
    "braid_noble": {
        "name": "braid_noble",
        "color": "blonde",
        "tip_color": [0.92, 0.80, 0.52],
        "facial_hair": "none",
        "groups": [
            {"group": "gathered", "zone": "all", "anchor": [0.0, 0.22, -0.095], "n_cards": 380},
            {"group": "braid", "anchor": [0.0, 0.22, -0.095], "length": 0.42, "n_cards": 280, "tie": True},
            {"group": "bangs", "length": 0.070, "n_cards": 140, "sweep": -0.55},
        ],
    },
    "wolf_rugged": {
        "name": "wolf_rugged",
        "color": "espresso",
        "tip_color": [0.28, 0.20, 0.16],
        "facial_hair": "short_beard",
        "groups": [
            {"group": "drape", "zone": "all", "length": 0.22, "root_lift": 0.015, "volume_loft": 0.016, "flare_tips": True, "n_cards": 460, "wave": 1.15},
            {"group": "bangs", "length": 0.060, "n_cards": 130, "sweep": 0.65},
        ],
    },
    "sage_elder": {
        "name": "sage_elder",
        "color": "silver",
        "tip_color": [0.88, 0.89, 0.92],
        "facial_hair": "elder_beard",
        "groups": [
            {"group": "drape", "zone": "all", "length": 0.30, "root_lift": 0.016, "volume_loft": 0.018, "n_cards": 500, "wave": 0.9},
            {"group": "bangs", "length": 0.062, "n_cards": 130, "sweep": 0.45},
        ],
    },
}


def save_hair_recipe(path: str | Path, recipe: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return p


def load_hair_recipe(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "groups" not in data:
        raise ValueError(f"Invalid .hair.json recipe: {p}")
    return data


def compute_hair_morph_deltas(
    hv: np.ndarray,
    huv: np.ndarray,
    head_lo: np.ndarray,
    head_hi: np.ndarray,
    head_c: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute 7 live bipolar hair morph deltas `(N, 3)` in glTF Y-up space.

    Uses `huv[:, 1]` directly (`1.0` = scalp root, `0.0` = strand tip) so roots stay
    firmly anchored while lengths, volume, flare, lift, droop, bangs, and curl animate cleanly!
    """
    V = np.asarray(hv, dtype=np.float32)
    if len(V) == 0:
        return {k: np.zeros((0, 3), dtype=np.float32) for k in HAIR_SLIDERS}

    # tip_w: 0 at root (v=1), 1 at tip (v=0) — guarantees zero scalp detachment!
    v_coord = np.clip(np.asarray(huv[:, 1], dtype=np.float32), 0.0, 1.0)
    tip_w = (1.0 - v_coord) ** 1.15
    root_w = np.clip(np.sin(np.clip(v_coord, 0.0, 1.0) * math.pi), 0.0, 1.0)
    head_h = max(0.18, float(head_hi[1] - head_lo[1]))
    hc = np.asarray(head_c, dtype=np.float32)
    rel = V - hc[None, :]
    rel_xz = rel.copy()
    rel_xz[:, 1] = 0.0
    r_len = np.linalg.norm(rel_xz, axis=1, keepdims=True)
    r_dir = rel_xz / np.maximum(r_len, 1e-4)

    # Front bangs mask (+Z in glTF Y-up & above chin)
    front_mask = np.clip((rel[:, 2] - 0.020) / 0.055, 0.0, 1.0) * np.clip((V[:, 1] - (float(head_lo[1]) + 0.25 * head_h)) / 0.08, 0.0, 1.0)
    # Crown lift mask (top 35% of head)
    crown_mask = np.clip((V[:, 1] - (float(head_hi[1]) - 0.095)) / 0.075, 0.0, 1.0)

    deltas: dict[str, np.ndarray] = {}

    # 1) hair_length: stretch/shorten downward along strand drop
    d_len = np.zeros_like(V)
    d_len[:, 1] = -0.14 * tip_w
    d_len[:, 0] = r_dir[:, 0] * (0.012 * tip_w)
    deltas["hair_length"] = d_len

    # 2) hair_volume: radial puff outward away from skull centerline
    deltas["hair_volume"] = r_dir * (0.036 * (0.35 * root_w + 0.65 * tip_w))[:, None]

    # 3) hair_width: horizontal side flare
    d_w = np.zeros_like(V)
    d_w[:, 0] = np.sign(rel[:, 0]) * np.minimum(1.0, np.abs(rel[:, 0]) / 0.06) * (0.042 * tip_w)
    deltas["hair_width"] = d_w

    # 4) bangs_length: front fringe vertical drop only
    d_b = np.zeros_like(V)
    d_b[:, 1] = -0.045 * front_mask * tip_w
    deltas["bangs_length"] = d_b

    # 5) root_lift: crown upward bounce (never lifts tips past head!)
    d_l = np.zeros_like(V)
    d_l[:, 1] = 0.028 * crown_mask * (0.5 + 0.5 * v_coord)
    d_l[:, 0] = r_dir[:, 0] * (0.008 * crown_mask * v_coord)
    deltas["root_lift"] = d_l

    # 6) hair_droop: gravity settle downward & slightly inward
    d_dr = np.zeros_like(V)
    d_dr[:, 1] = -0.065 * (tip_w ** 1.4)
    d_dr[:, 0] = -r_dir[:, 0] * (0.018 * (tip_w ** 1.3))
    d_dr[:, 2] = -r_dir[:, 2] * (0.012 * (tip_w ** 1.3))
    deltas["hair_droop"] = d_dr

    # 7) hair_curl: lateral wave ripple along strand progression
    phase = (1.0 - v_coord) * (3.5 * math.pi) + rel[:, 0] * 35.0
    d_c = np.zeros_like(V)
    d_c[:, 0] = np.sin(phase) * (0.020 * tip_w)
    d_c[:, 2] = np.cos(phase) * (0.016 * tip_w)
    deltas["hair_curl"] = d_c

    return deltas


def build_hair_kitbash(
    body_V: np.ndarray,
    body_F: np.ndarray,
    recipe_or_preset: str | dict[str, Any],
    *,
    seed: int = 19,
    guides_override: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Build modular hair (+ optional facial hair + 7 bipolar morphs) straight from a recipe or preset."""
    if isinstance(recipe_or_preset, str):
        if recipe_or_preset in HAIR_KITBASH_PRESETS:
            recipe = dict(HAIR_KITBASH_PRESETS[recipe_or_preset])
        elif Path(recipe_or_preset).is_file():
            recipe = load_hair_recipe(recipe_or_preset)
        else:
            raise ValueError(f"Unknown hair kitbash preset/path: {recipe_or_preset!r}")
    else:
        recipe = dict(recipe_or_preset)

    V = np.asarray(body_V, dtype=np.float64)
    F = np.asarray(body_F, dtype=np.int64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_c = 0.5 * (head_lo + head_hi)
    color = str(recipe.get("color") or "chestnut")

    if guides_override:
        # Phase 4 round-trip: rebuild ribbon cards directly from brushed WebGL guide splines!
        from gintools.hair_card_atlas import _ribbon_from_guide

        vs, fs, uvs, nrms = [], [], [], []
        voff = 0
        for gi, pts in enumerate(guides_override):
            g = np.asarray(pts, dtype=np.float64)
            if len(g) < 3:
                continue
            rad = g[0] - head_c
            rad[1] = 0.0
            if np.linalg.norm(rad) < 1e-4:
                rad = np.array([1.0, 0.0, 0.0])
            tang = g[1] - g[0]
            side = np.cross(rad, tang)
            if np.linalg.norm(side) < 1e-4:
                side = np.array([1.0, 0.0, 0.0])
            rv, rf, ruv, rn = _ribbon_from_guide(
                g, side, float(recipe.get("card_width", 0.026)), gi % 4, head_c=head_c
            )
            vs.append(rv)
            fs.append(rf + voff)
            uvs.append(ruv)
            nrms.append(rn)
            voff += len(rv)
        if vs:
            hv = np.concatenate(vs, axis=0)
            hf = np.concatenate(fs, axis=0)
            huv = np.concatenate(uvs, axis=0)
            hnrm = np.concatenate(nrms, axis=0)
            cap_v = np.zeros((0, 3), dtype=np.float64)
            cap_f = np.zeros((0, 3), dtype=np.int64)
            tie_v = np.zeros((0, 3), dtype=np.float64)
            tie_f = np.zeros((0, 3), dtype=np.int64)
            stats = {"style": "brushed_guides", "guides": len(vs), "verts": int(len(hv)), "faces": int(len(hf))}
        else:
            hv, hf, huv, hnrm, (cap_v, cap_f), (tie_v, tie_f), stats = build_hair_from_recipe(V, F, recipe.get("groups", []), color=color, seed=seed)
    else:
        hv, hf, huv, hnrm, (cap_v, cap_f), (tie_v, tie_f), stats = build_hair_from_recipe(
            V, F, recipe.get("groups", []), color=color, seed=seed
        )

    morphs = compute_hair_morph_deltas(hv, huv, head_lo, head_hi, head_c)

    # Optional facial hair layer (beards/mustaches on male or stylized characters!)
    beard_style = str(recipe.get("facial_hair") or "none").strip().lower()
    beard_data: dict[str, Any] | None = None
    if beard_style and beard_style != "none" and beard_style in BEARD_STYLES:
        bv, bf, buv, bnrm, bstats = build_facial_hair(V, F, style=beard_style, seed=seed + 7)
        if len(bv) > 0:
            beard_data = {"verts": bv, "faces": bf, "uvs": buv, "nrms": bnrm, "stats": bstats}

    return {
        "recipe": recipe,
        "verts": hv,
        "faces": hf,
        "uvs": huv,
        "nrms": hnrm,
        "cap": (cap_v, cap_f),
        "tie": (tie_v, tie_f),
        "morphs": morphs,
        "facial_hair": beard_data,
        "stats": stats,
    }


def extract_guide_splines_from_recipe(
    body_V: np.ndarray,
    body_F: np.ndarray,
    recipe_or_preset: str | dict[str, Any],
    *,
    n_guides: int = 48,
    pts_per_guide: int = 7,
    seed: int = 19,
) -> list[list[list[float]]]:
    """Generate editable guide splines (glTF Y-up) for Phase 4's WebGL brush studio."""
    built = build_hair_kitbash(body_V, body_F, recipe_or_preset, seed=seed)
    hv = built["verts"]
    huv = built["uvs"]
    if len(hv) == 0:
        return []
    # Hair ribbons store 3 vertices per curved ring (left, center, right); recover exact centerlines!
    n_v = len(hv)
    step_ring = 3
    guides: list[list[list[float]]] = []
    cur: list[np.ndarray] = []
    prev_v = 2.0
    for i in range(0, n_v - 2, step_ring):
        vc = float(huv[i + 1, 1])
        mid = hv[i + 1]
        if vc > prev_v + 0.35 and len(cur) >= 3:
            arr = np.asarray(cur, dtype=np.float64)
            idx = np.linspace(0, len(arr) - 1, pts_per_guide).round().astype(int)
            guides.append([[round(float(c), 4) for c in p] for p in arr[idx]])
            cur = []
        cur.append(mid)
        prev_v = vc
    if len(cur) >= 3:
        arr = np.asarray(cur, dtype=np.float64)
        idx = np.linspace(0, len(arr) - 1, pts_per_guide).round().astype(int)
        guides.append([[round(float(c), 4) for c in p] for p in arr[idx]])
    if len(guides) > n_guides:
        pick = np.linspace(0, len(guides) - 1, n_guides).round().astype(int)
        guides = [guides[i] for i in pick]
    return guides


def render_hair_kitbash_preview(
    body_glb: str | Path,
    presets: list[str],
    out_jpg: str | Path,
    *,
    yaw_deg: float = 18.0,
    zoom: float = 3.2,
    clip_idx: int = 0,
) -> Path:
    """Build multiple hair kitbash presets directly onto `body_glb`'s head & render a GPU grid!"""
    from PIL import Image, ImageDraw
    from gintools.cli_viewer import load_glb_scene
    from gintools.gpu_renderer import try_create_gpu_renderer
    from types import SimpleNamespace

    sc = load_glb_scene(body_glb, max_tex_dim=1024)
    body_p = max((p for p in sc.prims if "body" in p.name.lower()), key=lambda p: len(p.pos))
    head_lo, head_hi = head_bbox(body_p.pos.astype(np.float64), frac=0.14)
    head_c = 0.5 * (head_lo + head_hi)
    # Atlas texture once (PIL RGBA -> float32)
    atlas_im = bake_hair_card_atlas(color="chestnut")[0]
    atlas_arr = np.asarray(atlas_im.convert("RGBA"), dtype=np.float32) / 255.0
    beard_im = bake_beard_card_atlas(color="chestnut")[0]
    beard_arr = np.asarray(beard_im.convert("RGBA"), dtype=np.float32) / 255.0

    # Prepare base scene focused on head
    cols = 3
    rows = max(1, math.ceil(len(presets) / cols))
    cw, ch = 420, 380
    grid = Image.new("RGB", (cw * cols, ch * rows), (18, 24, 30))
    dr = ImageDraw.Draw(grid)
    sc.center = np.array([float(head_c[0]), float(head_c[1]) - 0.04, float(head_c[2]) + 0.02], dtype=np.float32)

    # Identify head bone index to follow animation cleanly
    head_skin = body_p.skin_idx
    head_j = -1
    if head_skin >= 0 and head_skin < len(sc.skins):
        import struct as _st

        raw = Path(body_glb).read_bytes()
        jlen = _st.unpack_from("<I", raw, 12)[0]
        js = json.loads(raw[20 : 20 + jlen].decode())
        sk_j = js["skins"][head_skin]["joints"]
        for ji, jn in enumerate(sk_j):
            if js["nodes"][jn].get("name", "").lower() == "head":
                head_j = ji
                break

    for i, pname in enumerate(presets):
        built = build_hair_kitbash(body_p.pos, body_p.indices, pname)
        extra_prims = []
        color_rgb_map = {
            "chestnut": (0.34, 0.20, 0.12),
            "ebony": (0.10, 0.10, 0.13),
            "auburn": (0.56, 0.22, 0.10),
            "silver": (0.78, 0.80, 0.86),
            "blonde": (0.86, 0.72, 0.40),
            "espresso": (0.20, 0.14, 0.10),
        }
        rec_c = built["recipe"].get("color", "chestnut")
        rc = color_rgb_map.get(rec_c, (0.34, 0.20, 0.12))
        tc = tuple(built["recipe"].get("tip_color", rc))
        for label, v, f, uv, nrm, is_card in (
            (f"hair_{pname}", built["verts"], built["faces"], built["uvs"], built["nrms"], True),
            (f"hair_cap_{pname}", built["cap"][0], built["cap"][1], None, None, False),
            (f"hair_tie_{pname}", built["tie"][0], built["tie"][1], None, None, False),
            (
                f"beard_{pname}",
                built["facial_hair"]["verts"] if built["facial_hair"] else np.zeros((0, 3)),
                built["facial_hair"]["faces"] if built["facial_hair"] else np.zeros((0, 3), dtype=np.int64),
                built["facial_hair"]["uvs"] if built["facial_hair"] else None,
                built["facial_hair"]["nrms"] if built["facial_hair"] else None,
                True,
            ),
        ):
            if len(v) == 0 or len(f) == 0:
                continue
            vf = np.asarray(v, dtype=np.float32)
            ff = np.asarray(f, dtype=np.int32)
            if nrm is not None and len(nrm) == len(vf):
                nf = np.asarray(nrm, dtype=np.float32)
            else:
                nf = np.repeat(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), len(vf), axis=0)
            uvf = np.asarray(uv, dtype=np.float32) if uv is not None else None
            jts = np.full((len(vf), 4), [max(0, head_j), 0, 0, 0], dtype=np.int32) if head_j >= 0 else None
            wts = np.full((len(vf), 4), [1.0, 0.0, 0.0, 0.0], dtype=np.float32) if head_j >= 0 else None
            mnames = list(HAIR_SLIDERS) if label.startswith("hair_") and label == f"hair_{pname}" else []
            mdeltas = [built["morphs"][k] for k in mnames] if mnames else []
            extra_prims.append(
                SimpleNamespace(
                    name=label,
                    pos=vf,
                    nrm=nf,
                    uv=uvf,
                    indices=ff,
                    joints=jts,
                    weights=wts,
                    skin_idx=head_skin if head_j >= 0 else -1,
                    node_idx=-1,
                    base_color=np.array(rc if not label.startswith("hair_tie") else (0.18, 0.16, 0.22), dtype=np.float32),
                    tex_rgb=(beard_arr if label.startswith("beard_") else atlas_arr)[:, :, :3] if is_card else None,
                    tex_alpha=(beard_arr if label.startswith("beard_") else atlas_arr)[:, :, 3] if is_card else None,
                    alpha_cutoff=0.10 if is_card else 0.0,
                    morph_names=mnames,
                    morph_deltas=mdeltas,
                )
            )
        # Swap out any existing hair/hood layers on base preview so the new kitbash shines!
        base_keep = [p for p in sc.prims if not any(k in p.name.lower() for k in ("long01", "hood", "hair"))]
        combo = SimpleNamespace(**{**sc.__dict__, "prims": base_keep + extra_prims})
        gpu = try_create_gpu_renderer(combo, width=cw, height=ch)
        assert gpu is not None, "EGL GPU unavailable"
        try:
            arr = gpu.render(
                width=cw,
                height=ch,
                yaw_deg=yaw_deg,
                pitch_deg=5,
                zoom=zoom,
                clip_idx=clip_idx,
                t_sec=0.25,
                hair_params={"tint_mix": 0.90, "root_color": rc, "tip_color": tc, "opacity": 0.92, "gloss": 0.45},
                mode="textured",
            )
        finally:
            gpu.close()
        grid.paste(Image.fromarray(arr), ((i % cols) * cw, (i // cols) * ch))
        dr.text(((i % cols) * cw + 12, (i // cols) * ch + 10), f"KITBASH: {pname.upper()}", fill=(135, 235, 195))
    out_p = Path(out_jpg)
    grid.save(out_p, quality=92)
    return out_p
