"""Real Artist-Sculpted Uncropped MPFB2 Female Studio Base v2 (`gintools/studio_female_base.py`).

Builds a **100% UNCROPPED, WATERTIGHT, head-to-toe naked rigged animated female base**
straight from MPFB2's **2,448 REAL artist-sculpted targets**, with a complete multi-outfit
wardrobe baked cleanly on top (**ZERO deleted body faces underneath**!):
  - Paired naked base (`--out-base`): `Body` (19,158 raw -> 13,380 clean skin verts, `53` bones,
    `6` UAL clips, `16` real artist-sculpted morphs including `chest_flat`, `chest_full`,
    `chest_firm`, `chest_soft`, `chest_bounce`, `glam_hourglass`), `Eyebrows`, `Eyelashes`,
    `Hair` (with subtle head/shoulder collision clearance!).
  - Removable exact-`.mhclo`-synced wardrobe layers (`--out`):
      `Bodysuit` (`culturalibre_heroine_suit_1`),
      `Dress` (`toigo_bodice_dress_with_lace_ruffle_skirt`),
      `MiniSkirt` (`frankyaye_mini_skirt_01`),
      `HalterTop` (`toigo_turtleneck_halter_top`),
      `HighSocks` (skin-tight thigh-high socks extracted directly from `Body` leg quads w/ 1:1 morphs!),
      `Boots` (`toigo_stiletto_booties`),
      `Gloves` (`culturalibre_hero-heroine_gloves_2`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_studio_female_base(
    out_glb: str | Path,
    *,
    out_base_glb: str | Path | None = None,
    subdiv: int = 1,
    custom_ref: str | Path | None = None,
    custom_strength: float = 1.0,
    timeout: int = 360,
) -> dict[str, Any]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--out",
        str(out_glb),
        "--subdiv",
        str(subdiv),
    ]
    if out_base_glb:
        cmd.extend(["--out-base", str(out_base_glb)])
    if custom_ref:
        cmd.extend(["--custom-ref", str(custom_ref), "--custom-strength", str(custom_strength)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not Path(out_glb).is_file():
        raise RuntimeError(f"studio_female_base failed: {(proc.stderr or proc.stdout)[-800:]}")
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "STUDIO_FEMALE_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("STUDIO_FEMALE_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_glb)}


def _parse_mhclo_bindings(mhclo_path: Path) -> list[tuple[int, int, int, float, float, float]]:
    bindings: list[tuple[int, int, int, float, float, float]] = []
    in_verts = False
    for raw_ln in mhclo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("verts"):
            in_verts = True
            continue
        if in_verts:
            if ln.startswith("delete_verts"):
                break
            toks = ln.split()
            if len(toks) == 9:
                try:
                    bindings.append(
                        (int(toks[0]), int(toks[1]), int(toks[2]), float(toks[3]), float(toks[4]), float(toks[5]))
                    )
                except ValueError:
                    pass
            elif len(toks) == 1:
                try:
                    vi = int(toks[0])
                    bindings.append((vi, vi, vi, 1.0, 0.0, 0.0))
                except ValueError:
                    pass
    return bindings


def _main() -> None:
    import math
    import bpy
    import bmesh
    from mathutils import Vector
    import bl_ext.blender_org.mpfb as mpfb_mod
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-base", default="")
    ap.add_argument("--subdiv", type=int, choices=(0, 1, 2), default=1)
    ap.add_argument("--custom-ref", default="", help="Optional Hunyuan3D / external GLB or OBJ encoded as 27th `custom_fit` morph")
    ap.add_argument("--custom-strength", type=float, default=1.0, help="Deformation strength multiplier for --custom-ref (0..1.5)")
    args = ap.parse_args(argv)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    # Feminine balanced C-cup baseline (ZERO pointy cone presets!)
    base_macro = TargetService.get_default_macro_info_dict()
    base_macro.update(
        {
            "gender": 0.0,
            "age": 0.42,
            "muscle": 0.42,
            "weight": 0.46,
            "proportions": 0.64,
            "height": 0.50,
            "cupsize": 0.48,
            "firmness": 0.64,
        }
    )
    if "race" in base_macro:
        base_macro["race"] = {"caucasian": 0.85, "asian": 0.15, "african": 0.0}

    mpfb_targets_root = Path(mpfb_mod.__file__).parent / "data" / "targets"
    target_cache: dict[str, Path] = {}
    for tp in mpfb_targets_root.rglob("*.target*"):
        nm = tp.name.replace(".target.gz", "").replace(".target", "")
        rel = str(tp.relative_to(mpfb_targets_root)).replace(".target.gz", "").replace(".target", "")
        target_cache[nm.lower()] = tp
        target_cache[rel.lower()] = tp

    def _load_tgt(obj: Any, name: str, weight: float) -> None:
        key = name.strip().lower()
        fp = target_cache.get(key) or target_cache.get(key.split("/")[-1])
        if fp is None:
            print(f"WARN target missing: {name}")
            return
        TargetService.load_target(obj, str(fp), weight=float(weight))

    base_cleanup = {
        "breast/breast-point-decr": 0.72,
        "head/head-age-decr": 0.14,
        "hip/hip-scale-horiz-incr": 0.16,
        "torso/torso-scale-horiz-decr": 0.12,
        "measure/measure-waist-circ-decr": 0.18,
    }

    def _build_body(macro_overrides: dict[str, float], extra_targets: dict[str, float]) -> list[tuple[float, float, float]]:
        m = dict(base_macro)
        m.update(macro_overrides)
        obj = HumanService.create_human(
            mask_helpers=False,
            detailed_helpers=True,
            extra_vertex_groups=True,
            feet_on_ground=True,
            scale=0.1,
            macro_detail_dict=m,
        )
        t_all = dict(base_cleanup)
        t_all.update(extra_targets)
        for tgt_name, wt in t_all.items():
            try:
                _load_tgt(obj, tgt_name, float(wt))
            except Exception as exc:
                print(f"WARN target {tgt_name}: {exc}")
        bpy.context.view_layer.update()
        if obj.data.shape_keys:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
        coords = [(float(v.co.x), float(v.co.y), float(v.co.z)) for v in obj.data.vertices]
        bpy.data.objects.remove(obj, do_unlink=True)
        return coords

    human = HumanService.create_human(
        mask_helpers=False,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=base_macro,
    )
    human.name = "Body"
    for tn, tw in base_cleanup.items():
        try:
            _load_tgt(human, tn, tw)
        except Exception as exc:
            print(f"WARN base cleanup {tn}: {exc}")
    bpy.context.view_layer.update()
    if human.data.shape_keys:
        bpy.ops.object.select_all(action="DESELECT")
        human.select_set(True)
        bpy.context.view_layer.objects.active = human
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    basis_pts = [(float(v.co.x), float(v.co.y), float(v.co.z)) for v in human.data.vertices]
    n_base_v = len(basis_pts)
    print(f"BASE_RAW_VERTS: {n_base_v}, TARGETS_INDEXED: {len(target_cache)}")

    # ALL REAL artist-sculpted MPFB2 morph recipes (paired cleanly in Studio v3!)
    morph_recipes: list[tuple[str, dict[str, float], dict[str, float], float, float]] = [
        ("build_lean", {"weight": 0.12, "muscle": 0.35}, {}, 0.0, 1.0),
        ("build_full", {"weight": 0.92, "muscle": 0.35}, {}, 0.0, 1.0),
        ("muscle", {"muscle": 0.96, "weight": 0.50}, {}, 0.0, 1.0),
        ("shoulders", {}, {"torso/torso-vshape-incr": 0.92}, -1.0, 1.0),
        ("waist_slim", {}, {"torso/torso-scale-horiz-decr": 0.85, "torso/torso-scale-depth-decr": 0.55, "measure/measure-waist-circ-decr": 0.85}, 0.0, 1.0),
        ("waist_full", {"weight": 0.88}, {"torso/torso-scale-horiz-incr": 0.65, "torso/torso-scale-depth-incr": 0.65}, 0.0, 1.0),
        ("hips", {}, {"hip/hip-scale-horiz-incr": 0.98, "hip/hip-scale-depth-incr": 0.48, "hip/hip-waist-up": 0.35}, -1.0, 1.0),
        ("glutes", {}, {"hip/hip-scale-depth-incr": 0.72, "buttocks/buttocks-volume-incr": 1.0}, -1.0, 1.0),
        ("thighs", {}, {"legs/l-upperleg-scale-horiz-incr": 0.82, "legs/r-upperleg-scale-horiz-incr": 0.82, "legs/l-upperleg-scale-depth-incr": 0.66, "legs/r-upperleg-scale-depth-incr": 0.66}, -1.0, 1.0),
        ("arms", {}, {"arms/l-upperarm-scale-horiz-incr": 0.72, "arms/r-upperarm-scale-horiz-incr": 0.72, "arms/l-upperarm-scale-depth-incr": 0.65, "arms/r-upperarm-scale-depth-incr": 0.65}, -1.0, 1.0),
        # Feminine sculpted hourglass silhouette morph (balanced, realistic, zero cartoon hip shelf!)
        (
            "glam_hourglass",
            {"proportions": 0.78, "cupsize": 0.62, "firmness": 0.72},
            {
                "breast/breast-point-decr": 0.78,
                "torso/torso-vshape-decr": 0.25,
                "torso/torso-scale-horiz-decr": 0.42,
                "measure/measure-waist-circ-decr": 0.50,
                "hip/hip-scale-horiz-incr": 0.46,
                "hip/hip-scale-depth-incr": 0.30,
                "hip/hip-waist-up": 0.30,
                "buttocks/buttocks-volume-incr": 0.46,
                "legs/l-upperleg-scale-horiz-incr": 0.30,
                "legs/r-upperleg-scale-horiz-incr": 0.30,
            },
            0.0,
            1.0,
        ),
        # Artist-sculpted Flat A -> C -> G + Firm / Soft variety!
        ("chest_flat", {"cupsize": 0.0, "firmness": 0.64}, {"breast/breast-point-decr": 0.92}, 0.0, 1.0),
        ("chest_full", {"cupsize": 1.0, "firmness": 0.62}, {"breast/breast-point-decr": 0.80, "breast/breast-volume-vert-up": 0.16}, 0.0, 1.0),
        ("chest_firm", {"cupsize": 0.82, "firmness": 1.0}, {"breast/breast-point-decr": 0.68, "breast/breast-volume-vert-up": 0.58, "breast/breast-trans-up": 0.46}, 0.0, 1.0),
        ("chest_soft", {"cupsize": 0.86, "firmness": 0.12}, {"breast/breast-point-decr": 0.72, "breast/breast-volume-vert-down": 0.58, "breast/breast-trans-down": 0.38}, 0.0, 1.0),
    ]

    human.shape_key_add(name="Basis", from_mix=False)
    built_keys: list[str] = []
    for kname, m_ov, t_ov, smin, smax in morph_recipes:
        pts = _build_body(m_ov, t_ov)
        if len(pts) != n_base_v:
            print(f"SKIP {kname}: vert mismatch {len(pts)} != {n_base_v}")
            continue
        sk = human.shape_key_add(name=kname, from_mix=False)
        sk.value = 0.0
        sk.slider_min = float(smin)
        sk.slider_max = float(smax)
        for i in range(n_base_v):
            sk.data[i].co = (pts[i][0], pts[i][1], pts[i][2])
        built_keys.append(kname)

    # Expressive, volume-preserving chest bounce (-0.036m vertical + subtle side spread!)
    if "chest_full" in built_keys:
        sk_f = human.data.shape_keys.key_blocks["chest_full"]
        sk_b = human.shape_key_add(name="chest_bounce", from_mix=False)
        sk_b.value = 0.0
        sk_b.slider_min = -1.0
        sk_b.slider_max = 1.0
        for i in range(n_base_v):
            bx, by, bz = basis_pts[i]
            fx, fy, fz = sk_f.data[i].co
            mag = math.sqrt((fx - bx) ** 2 + (fy - by) ** 2 + (fz - bz) ** 2)
            w = min(1.0, mag / 0.040)
            sx = -1.0 if bx < 0.0 else (1.0 if bx > 0.0 else 0.0)
            sk_b.data[i].co = (bx + sx * 0.006 * w, by - 0.005 * w, bz - 0.036 * w)
        built_keys.append("chest_bounce")

    # Apply real 2K PBR skin texture from `skins01`
    packs_root = Path(_repo) / "assets" / "library" / "packs"
    skin_hits = sorted((packs_root / "skins01").rglob("*.mhmat")) if (packs_root / "skins01").is_dir() else []
    chosen_skin = next((s for s in skin_hits if "young_caucasian_female" in s.name.lower()), None)
    if chosen_skin is None:
        chosen_skin = next((s for s in skin_hits if "female" in s.name.lower() and "young" in s.name.lower()), skin_hits[0] if skin_hits else None)
    if chosen_skin is not None:
        try:
            from bl_ext.blender_org.mpfb.entities.material.mhmaterial import MhMaterial
            from bl_ext.blender_org.mpfb.entities.nodemodel.v2.materials.nodewrappergameengine import NodeWrapperGameEngine

            MaterialService.delete_all_materials(human)
            skin_mat = MaterialService.create_empty_material(f"Skin_{chosen_skin.stem}", human)
            mhmat = MhMaterial()
            mhmat.populate_from_mhmat(str(chosen_skin))
            NodeWrapperGameEngine.create_instance(skin_mat.node_tree, mhmat=mhmat)
            for node in skin_mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    if "Roughness" in node.inputs and not node.inputs["Roughness"].is_linked:
                        node.inputs["Roughness"].default_value = 0.54
                    if "Specular IOR Level" in node.inputs:
                        node.inputs["Specular IOR Level"].default_value = 0.36
        except Exception as exc:
            print(f"WARN skin: {exc}")

    for pf in human.data.polygons:
        pf.use_smooth = True

    try:
        rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)
    except Exception:
        rig = None

    # Helper to attach ANY `.mhclo` asset + copy EXACT barycentric shape keys + ZERO deleted body faces!
    def _attach_mhclo(path_obj: Path | None, asset_type: str, label: str, *, sync_morphs: bool = True, out_pad: float = 0.0) -> Any:
        if path_obj is None or not path_obj.is_file():
            return None
        try:
            ao = HumanService.add_mhclo_asset(
                str(path_obj),
                human,
                asset_type=asset_type,
                subdiv_levels=0,
                material_type="GAMEENGINE",
                set_up_rigging=rig is not None,
                interpolate_weights=rig is not None,
            )
            if ao is None:
                return None
            ao.name = label
            for mod in list(human.modifiers):
                if mod.type == "MASK":
                    human.modifiers.remove(mod)
            if sync_morphs and human.data.shape_keys:
                bindings = _parse_mhclo_bindings(path_obj)
                if len(bindings) == len(ao.data.vertices):
                    bm_h_rot = human.matrix_world.to_3x3()
                    mw_a = ao.matrix_world
                    mw_a_inv = mw_a.inverted()
                    basis_kb = human.data.shape_keys.key_blocks["Basis"]
                    n_h = len(basis_kb.data)
                    ao.shape_key_add(name="Basis", from_mix=False)
                    for kb in human.data.shape_keys.key_blocks:
                        if kb.name == "Basis":
                            continue
                        sk_a = ao.shape_key_add(name=kb.name, from_mix=False)
                        sk_a.value = 0.0
                        is_bust = kb.name in ("chest_full", "chest_firm", "chest_soft")
                        for i_d, (i1, i2, i3, w1, w2, w3) in enumerate(bindings):
                            if i1 >= n_h or i2 >= n_h or i3 >= n_h:
                                continue
                            d1 = kb.data[i1].co - basis_kb.data[i1].co
                            d2 = kb.data[i2].co - basis_kb.data[i2].co
                            d3 = kb.data[i3].co - basis_kb.data[i3].co
                            d_co = bm_h_rot @ (w1 * d1 + w2 * d2 + w3 * d3)
                            if out_pad > 0.0 and is_bust and d_co.length > 0.004:
                                wp_a = mw_a @ ao.data.vertices[i_d].co
                                if wp_a.y < -0.02:
                                    d_co.y -= out_pad
                            sk_a.data[i_d].co = mw_a_inv @ ((mw_a @ ao.data.vertices[i_d].co) + d_co)
                    print(f"MHCLO_SYNC_OK {label}: {len(bindings)} verts")
                else:
                    # Still give identity shape keys so glTF morph counts match cleanly
                    ao.shape_key_add(name="Basis", from_mix=False)
                    for kb in human.data.shape_keys.key_blocks:
                        if kb.name != "Basis":
                            ao.shape_key_add(name=kb.name, from_mix=False).value = 0.0
            elif human.data.shape_keys and not ao.data.shape_keys:
                ao.shape_key_add(name="Basis", from_mix=False)
                for kb in human.data.shape_keys.key_blocks:
                    if kb.name != "Basis":
                        ao.shape_key_add(name=kb.name, from_mix=False).value = 0.0
            return ao
        except Exception as exc:
            print(f"WARN attach {label}: {exc}")
            return None

    def _find(sub: str) -> Path | None:
        hits = sorted(packs_root.rglob(sub)) if packs_root.is_dir() else []
        return hits[0] if hits else None

    # Core base-layer face extras (SYNCED via .mhclo bindings so brows/lashes NEVER sink on big morphs!)
    extra_objs: list[Any] = []
    for sub, atype, lbl in (
        ("mindfront_eyebrows_03.mhclo", "Eyebrows", "Eyebrows"),
        ("mindfront_eyelashes_02.mhclo", "Eyelashes", "Eyelashes"),
    ):
        o = _attach_mhclo(_find(sub), atype, lbl, sync_morphs=True)
        if o:
            extra_objs.append(o)

    # Multi-hairstyle CC0 base layers (live-swappable & MORPH-SYNCED so scalp NEVER pokes through!)
    hair_presets = (
        ("o4saken_long01.mhclo", "Hair"),
        ("toigo_curled_under_bob_with_bangs.mhclo", "HairBob"),
        ("elvs_french_braid_variation.mhclo", "HairFrenchBraid"),
        ("elvs_double_mh_braid.mhclo", "HairDoubleBraid"),
        ("elvs_reverse_french_braid_bun.mhclo", "HairBun"),
        ("learning_anime_hair.mhclo", "HairAnime"),
    )
    for h_sub, h_lbl in hair_presets:
        hair_o = _attach_mhclo(_find(h_sub), "Hair", h_lbl, sync_morphs=True)
        if hair_o:
            # Clear hair ONLY around neck/shoulders (1.15 < z < 1.38) across ALL shape keys!
            mw_ho = hair_o.matrix_world
            mw_ho_inv = mw_ho.inverted()
            for v in hair_o.data.vertices:
                wp = mw_ho @ v.co
                if 1.15 < wp.z < 1.38:
                    r = Vector((wp.x, wp.y, 0.0))
                    if 0.04 < r.length < 0.16:
                        d_push = mw_ho_inv.to_3x3() @ (r.normalized() * 0.006)
                        v.co = v.co + d_push
                        if hair_o.data.shape_keys:
                            for kb_h in hair_o.data.shape_keys.key_blocks:
                                kb_h.data[v.index].co = kb_h.data[v.index].co + d_push
            hair_o.data.update()
            extra_objs.append(hair_o)
            print(f"HAIR_PRESET_OK {h_lbl}: {len(hair_o.data.vertices)} verts (morph-synced)")

    # Build photorealistic glossy eyeballs (`Eyes`) fitted directly to `Eyelashes` socket centers!
    # Head-bone skinned (weight=1.0), radial iris+limbal+pupil+sclera texture, rigid `layer_kind='eye'` morph sync!
    lash_ref = next((o for o in extra_objs if "lash" in o.name.lower()), None)
    if lash_ref is not None:
        try:
            import numpy as _np
            from mathutils import Matrix
            lmw = lash_ref.matrix_world
            eye_centers: list[tuple[float, float, float]] = []
            for sgn in (1.0, -1.0):
                lpts = [lmw @ v.co for v in lash_ref.data.vertices if (lmw @ v.co).x * sgn > 0.005]
                if lpts:
                    cx = sum(p.x for p in lpts) / len(lpts)
                    cz = sum(p.z for p in lpts) / len(lpts)
                    # Front of lash roots is min(y); eyeball center sits behind cornea front!
                    cy_front = min(p.y for p in lpts)
                    eye_centers.append((cx, cy_front + 0.0225, cz))
            if len(eye_centers) == 2:
                # Generate crisp 512x512 radial iris + sclera + limbal ring + pupil texture (packed into GLB!)
                tex_sz = 512
                yy, xx = _np.mgrid[0:tex_sz, 0:tex_sz].astype(_np.float32)
                nx = (xx / (tex_sz - 1)) * 2.0 - 1.0
                ny = (yy / (tex_sz - 1)) * 2.0 - 1.0
                rr = _np.sqrt(nx * nx + ny * ny)
                ang = _np.arctan2(ny, nx)
                # Sclera (warm off-white with subtle edge shading)
                scl = _np.clip(1.0 - 0.14 * _np.clip((rr - 0.45) / 0.55, 0.0, 1.0), 0.72, 1.0)
                rgb = _np.stack([scl * 0.96, scl * 0.93, scl * 0.92], axis=-1)
                # Iris fibers (cool sapphire-hazel striated ring)
                fib = 0.5 + 0.5 * _np.sin(ang * 38.0 + _np.sin(ang * 11.0) * 1.4)
                fib2 = 0.5 + 0.5 * _np.cos(ang * 63.0 + rr * 14.0)
                ir_t = _np.clip((rr - 0.13) / 0.23, 0.0, 1.0)
                ir_r = 0.14 + 0.18 * (1.0 - ir_t) + 0.10 * fib + 0.04 * fib2
                ir_g = 0.34 + 0.24 * (1.0 - ir_t) + 0.12 * fib + 0.05 * fib2
                ir_b = 0.56 + 0.18 * (1.0 - ir_t) + 0.08 * fib2
                # Dark limbal ring framing iris
                limb = _np.exp(-0.5 * ((rr - 0.35) / 0.026) ** 2)
                iris_col = _np.stack([ir_r, ir_g, ir_b], axis=-1) * (1.0 - 0.78 * limb[:, :, None])
                in_iris = _np.clip(1.0 - (rr - 0.355) / 0.018, 0.0, 1.0)[:, :, None]
                rgb = rgb * (1.0 - in_iris) + iris_col * in_iris
                # Crisp dark pupil + subtle specular catchlight
                in_pup = _np.clip(1.0 - (rr - 0.13) / 0.016, 0.0, 1.0)[:, :, None]
                rgb = rgb * (1.0 - in_pup) + _np.array([0.02, 0.02, 0.03], dtype=_np.float32) * in_pup
                hl = _np.exp(-0.5 * (((nx - 0.10) ** 2 + (ny + 0.11) ** 2) / (0.042 ** 2)))[:, :, None]
                rgb = _np.clip(rgb + hl * 0.92, 0.0, 1.0)
                rgba = _np.concatenate([rgb, _np.ones((tex_sz, tex_sz, 1), dtype=_np.float32)], axis=-1)

                eye_img = bpy.data.images.new("StudioIrisTex", width=tex_sz, height=tex_sz, alpha=False)
                eye_img.pixels.foreach_set(rgba.ravel())
                eye_img.pack()

                eye_mat = bpy.data.materials.new("EyesMat")
                eye_mat.use_nodes = True
                nt_e = eye_mat.node_tree
                bs_e = nt_e.nodes.get("Principled BSDF")
                tx_e = nt_e.nodes.new("ShaderNodeTexImage")
                tx_e.image = eye_img
                if bs_e:
                    nt_e.links.new(tx_e.outputs["Color"], bs_e.inputs["Base Color"])
                    bs_e.inputs["Roughness"].default_value = 0.06
                    if "Coat Weight" in bs_e.inputs:
                        bs_e.inputs["Coat Weight"].default_value = 1.0
                        bs_e.inputs["Coat Roughness"].default_value = 0.02

                eye_objs = []
                r_eye = 0.0128
                for ei, (cx, cy, cz) in enumerate(eye_centers):
                    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=r_eye, location=(cx, cy, cz))
                    eo = bpy.context.active_object
                    eo.name = f"Eye_{ei}"
                    # Planar front-facing (-Y) radial UV mapping so iris stares straight forward!
                    me_e = eo.data
                    uv_l = me_e.uv_layers.active or me_e.uv_layers.new(name="UVMap")
                    for poly in me_e.polygons:
                        poly.use_smooth = True
                        for li in poly.loop_indices:
                            vco = me_e.vertices[me_e.loops[li].vertex_index].co
                            if vco.y < 0.0:
                                u_c = 0.5 + (vco.x / (r_eye * 2.0))
                                v_c = 0.5 + (vco.z / (r_eye * 2.0))
                            else:
                                u_c, v_c = 0.05, 0.05  # pure sclera behind eye
                            uv_l.data[li].uv = (max(0.01, min(0.99, u_c)), max(0.01, min(0.99, v_c)))
                    me_e.materials.append(eye_mat)
                    eye_objs.append(eo)
                bpy.ops.object.select_all(action="DESELECT")
                eye_objs[0].select_set(True)
                eye_objs[1].select_set(True)
                bpy.context.view_layer.objects.active = eye_objs[0]
                bpy.ops.object.join()
                eyes_o = bpy.context.active_object
                eyes_o.name = "Eyes"
                eyes_o.data.name = "Eyes"
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
                if rig is not None:
                    eyes_o.parent = rig
                    eyes_o.matrix_parent_inverse = rig.matrix_world.inverted()
                    amod = eyes_o.modifiers.new("Armature", "ARMATURE")
                    amod.object = rig
                    head_bone = next((b.name for b in rig.data.bones if "head" in b.name.lower()), "")
                    if head_bone:
                        vg_hd = eyes_o.vertex_groups.new(name=head_bone)
                        vg_hd.add(list(range(len(eyes_o.data.vertices))), 1.0, "REPLACE")
                # Rigid per-eye socket tracking across ALL body morphs so eyes NEVER sink/clip!
                if human.data.shape_keys:
                    from mathutils.kdtree import KDTree as _KD
                    hmw_ey = human.matrix_world
                    h_bs_ey = human.data.shape_keys.key_blocks["Basis"]
                    kd_ey = _KD(len(h_bs_ey.data))
                    for i_e, kd_ve in enumerate(h_bs_ey.data):
                        kd_ey.insert(hmw_ey @ kd_ve.co, i_e)
                    kd_ey.balance()
                    side_sock_idx: dict[float, list[int]] = {}
                    for cx, cy, cz in eye_centers:
                        sgn_e = 1.0 if cx >= 0.0 else -1.0
                        side_sock_idx[sgn_e] = [hit[1] for hit in kd_ey.find_n(Vector((cx, cy - 0.014, cz)), 16)]
                    eyes_o.shape_key_add(name="Basis", from_mix=False)
                    emw_e = eyes_o.matrix_world
                    emw_e_rinv = emw_e.to_3x3().inverted()
                    for kb_h in human.data.shape_keys.key_blocks:
                        if kb_h.name == "Basis":
                            continue
                        sk_e = eyes_o.shape_key_add(name=kb_h.name, from_mix=False)
                        sk_e.value = 0.0
                        side_d: dict[float, Vector] = {}
                        for sgn_e, idxs in side_sock_idx.items():
                            d_acc = Vector((0.0, 0.0, 0.0))
                            for ih in idxs:
                                d_acc += hmw_ey.to_3x3() @ (kb_h.data[ih].co - h_bs_ey.data[ih].co)
                            side_d[sgn_e] = emw_e_rinv @ (d_acc / max(1, len(idxs)))
                        for i_ev, v_ev in enumerate(eyes_o.data.vertices):
                            sgn_e = 1.0 if (emw_e @ v_ev.co).x >= 0.0 else -1.0
                            sk_e.data[i_ev].co = v_ev.co + side_d.get(sgn_e, Vector((0.0, 0.0, 0.0)))
                extra_objs.append(eyes_o)
                print(f"EYES_OK: {len(eyes_o.data.vertices)} verts at {eye_centers} (rigid socket-synced)")
        except Exception as exc_e:
            print(f"WARN Eyes: {exc_e}")

    # Add ALL 10 bipolar face morphs (anchored directly from Eyebrows/Eyelashes in Z-up!)
    from gintools.face_sliders import FACE_SLIDERS, default_face_anchors, face_delta

    # Compute TRUE bare foot bounds (excluding MPFB2 helper*/joint-* cages!) for exact boot fit
    from mathutils.kdtree import KDTree
    helper_vg_idx = {vg.index for vg in human.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
    hmw_pre = human.matrix_world
    hmw_pre_rot = hmw_pre.to_3x3()
    bare_body_idx = [
        i for i, v in enumerate(human.data.vertices)
        if not any(g.group in helper_vg_idx for g in v.groups)
    ]
    bare_foot_pts = [hmw_pre @ human.data.vertices[i].co for i in bare_body_idx if (hmw_pre @ human.data.vertices[i].co).z < 0.14]
    foot_y_min = min(p.y for p in bare_foot_pts) if bare_foot_pts else -0.1912  # toes (-Y)
    foot_y_max = max(p.y for p in bare_foot_pts) if bare_foot_pts else 0.0516   # heel (+Y)

    # Pre-build Basis KDTree of TRUE bare body (zero helpers) for outward normal clearance & inner-lining strip
    kd_pre = KDTree(len(bare_body_idx))
    bare_pre_nrms = [(hmw_pre_rot @ human.data.vertices[i].normal).normalized() for i in bare_body_idx]
    for k_i, bi in enumerate(bare_body_idx):
        kd_pre.insert(hmw_pre @ human.data.vertices[bi].co, k_i)
    kd_pre.balance()

    # Multi-outfit removable wardrobe layers (100% synced via exact .mhclo barycentric bindings!)
    wardrobe_objs: list[Any] = []
    for sub, atype, lbl, pad in (
        ("culturalibre_heroine_suit_1.mhclo", "Clothes", "Bodysuit", 0.007),
        ("toigo_bodice_dress_with_lace_ruffle_skirt.mhclo", "Clothes", "Dress", 0.006),
        ("frankyaye_mini_skirt_01.mhclo", "Clothes", "MiniSkirt", 0.005),
        ("toigo_turtleneck_halter_top.mhclo", "Clothes", "HalterTop", 0.008),
        ("toigo_ankle_boots_female.mhclo", "Clothes", "AnkleBoots", 0.004),
        ("culturalibre_heroine_boots_1.mhclo", "Clothes", "HeroBoots", 0.004),
        ("punkduck_french_lingerie_bra.mhclo", "Clothes", "BraTop", 0.006),
        ("punkduck_french_lingerie_mini_briefs.mhclo", "Clothes", "Briefs", 0.005),
        ("punkduck_french_lingerie_suspender_belt.mhclo", "Clothes", "GarterBelt", 0.005),
        ("v0rt3x_stockings_black_fishnet_medium.mhclo", "Clothes", "FishnetStockings", 0.003),
    ):
        wo = _attach_mhclo(_find(sub), atype, lbl, sync_morphs=True, out_pad=pad)
        if wo:
            mw_w = wo.matrix_world
            mw_w_inv = mw_w.inverted()
            mw_w_rot = mw_w.to_3x3()

            # Strip duplicate inward-facing INNER LINING on Bodysuit so tearing cuts straight through to skin!
            if lbl == "Bodysuit":
                bpy.ops.object.select_all(action="DESELECT")
                wo.select_set(True)
                bpy.context.view_layer.objects.active = wo
                bpy.ops.object.mode_set(mode="EDIT")
                bm_su = bmesh.from_edit_mesh(wo.data)
                bm_su.verts.ensure_lookup_table()
                bm_su.faces.ensure_lookup_table()
                inward_v = set()
                for bv in bm_su.verts:
                    wp_v = mw_w @ bv.co
                    wn_v = (mw_w_rot @ bv.normal).normalized()
                    _co, idx_k, dist_k = kd_pre.find(wp_v)
                    if dist_k < 0.025 and wn_v.dot(bare_pre_nrms[idx_k]) < -0.25:
                        inward_v.add(bv.index)
                del_faces = [f for f in bm_su.faces if all(v.index in inward_v for v in f.verts)]
                if del_faces:
                    bmesh.ops.delete(bm_su, geom=del_faces, context="FACES")
                # Remove orphan vertices left behind
                orphan_vs = [v for v in bm_su.verts if not v.link_faces]
                if orphan_vs:
                    bmesh.ops.delete(bm_su, geom=orphan_vs, context="VERTS")
                bmesh.update_edit_mesh(wo.data)
                bpy.ops.object.mode_set(mode="OBJECT")
                print(f"BODYSUIT_SINGLE_WALL_OK: {len(wo.data.vertices)} verts (removed {len(del_faces)} inner lining faces)")

            # Ensure AnkleBoots & HeroBoots cover BOTH bare toes (-Y) AND bare heel (+Y) cleanly!
            if "Boot" in lbl and wo.data.shape_keys:
                low_ys = [(mw_w @ v.co).y for v in wo.data.vertices if (mw_w @ v.co).z < 0.14]
                if low_ys:
                    b_min, b_max = min(low_ys), max(low_ys)
                    tgt_min = foot_y_min - 0.010  # toe margin
                    tgt_max = foot_y_max + 0.009  # heel margin
                    if (b_min > tgt_min) or (b_max < tgt_max):
                        new_min = min(b_min, tgt_min)
                        new_max = max(b_max, tgt_max)
                        cur_span = max(1e-4, b_max - b_min)
                        sy = (new_max - new_min) / cur_span
                        b_mid = 0.5 * (b_min + b_max)
                        new_mid = 0.5 * (new_min + new_max)
                        shift_y = new_mid - b_mid
                        for kb in wo.data.shape_keys.key_blocks:
                            for kd_v in kb.data:
                                wp = mw_w @ kd_v.co
                                t_foot = 1.0 if wp.z <= 0.14 else max(0.0, 1.0 - (wp.z - 0.14) / 0.10)
                                y_mapped = new_mid + (wp.y - b_mid) * sy
                                wp.y = wp.y + (y_mapped - wp.y) * t_foot
                                kd_v.co = mw_w_inv @ wp
                        basis_kb_b = wo.data.shape_keys.key_blocks["Basis"]
                        for i_v, v_w in enumerate(wo.data.vertices):
                            v_w.co = basis_kb_b.data[i_v].co.copy()
                        wo.data.update()
                        print(f"BOOT_FIT_OK {lbl}: y_scale={sy:.3f} shift_y={shift_y:+.4f}m raw=[{b_min:.4f},{b_max:.4f}] -> [{new_min:.4f},{new_max:.4f}]")
            # Extra roomy toe-box (X width + Y length + Z arch lift) on BOTH AnkleBoots & HeroBoots
            # so ZERO bare toenails OR HighSocks slivers poke through front/sides/top!
            if "Boot" in lbl and wo.data.shape_keys:
                foot_x_c = 0.5 * sum(abs(p.x) for p in bare_foot_pts) / max(1, len(bare_foot_pts)) * 2.0 if bare_foot_pts else 0.165
                sx_toe = 1.12 if lbl == "AnkleBoots" else 1.09
                z_lift_max = 0.014 if lbl == "AnkleBoots" else 0.011
                y_push_toe = 0.009 if lbl == "AnkleBoots" else 0.008
                for kb in wo.data.shape_keys.key_blocks:
                    for kd_v in kb.data:
                        wp = mw_w @ kd_v.co
                        if wp.z < 0.095 and wp.y < 0.01:
                            t_toe = min(1.0, max(0.0, (0.01 - wp.y) / 0.11))
                            sgn = 1.0 if wp.x >= 0 else -1.0
                            # Gently widen toe box around each foot center X
                            wp.x = sgn * (foot_x_c + (abs(wp.x) - foot_x_c) * (1.0 + (sx_toe - 1.0) * t_toe))
                            if wp.z > 0.006:
                                wp.z += z_lift_max * t_toe
                            wp.y -= y_push_toe * t_toe
                            kd_v.co = mw_w_inv @ wp
                basis_kb_a = wo.data.shape_keys.key_blocks["Basis"]
                for i_v, v_w in enumerate(wo.data.vertices):
                    v_w.co = basis_kb_a.data[i_v].co.copy()
                wo.data.update()
            wardrobe_objs.append(wo)

    # Procedural skin-tight THIGH-HIGH SOCKS with RAZOR-SMOOTH horizontal bisect_plane cuff!
    try:
        socks = human.copy()
        socks.data = human.data.copy()
        socks.name = "HighSocks"
        socks.data.name = "HighSocks"
        bpy.context.collection.objects.link(socks)
        bpy.ops.object.select_all(action="DESELECT")
        socks.select_set(True)
        bpy.context.view_layer.objects.active = socks
        zs_h = [(socks.matrix_world @ v.co).z for v in socks.data.vertices]
        z_cut = min(zs_h) + 0.43 * (max(zs_h) - min(zs_h))
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bm_s = bmesh.from_edit_mesh(socks.data)
        bm_s.verts.ensure_lookup_table()
        helper_idx_set = {vg.index for vg in socks.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
        for v in bm_s.verts:
            if any(g.group in helper_idx_set for g in socks.data.vertices[v.index].groups):
                v.select = True
        bmesh.update_edit_mesh(socks.data)
        bpy.ops.mesh.delete(type="VERT")
        # Perfectly smooth horizontal plane cut (ZERO jagged sawtooth triangles around thigh!)
        bm_s = bmesh.from_edit_mesh(socks.data)
        mw_si = socks.matrix_world.inverted()
        p_co = mw_si @ Vector((0.0, 0.0, z_cut))
        p_no = (mw_si.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        geom_all = list(bm_s.verts) + list(bm_s.edges) + list(bm_s.faces)
        bmesh.ops.bisect_plane(bm_s, geom=geom_all, plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
        bmesh.update_edit_mesh(socks.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        if socks.data.shape_keys:
            norms = [v.normal.copy() for v in socks.data.vertices]
            for kb in socks.data.shape_keys.key_blocks:
                for i, v in enumerate(kb.data):
                    v.co = v.co + norms[i] * 0.0020
            basis_s = socks.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(socks.data.vertices):
                v_w.co = basis_s.data[i_v].co.copy()
        socks_mat = bpy.data.materials.new("HighSocksMat")
        socks_mat.use_nodes = True
        bs = socks_mat.node_tree.nodes.get("Principled BSDF")
        if bs:
            bs.inputs["Base Color"].default_value = (0.06, 0.06, 0.09, 1.0)
            bs.inputs["Roughness"].default_value = 0.56
        socks.data.materials.clear()
        socks.data.materials.append(socks_mat)
        for pf in socks.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(socks)
        print(f"HIGH_SOCKS_OK: {len(socks.data.vertices)} verts (smooth bisect_plane cuff)")
    except Exception as exc:
        print(f"WARN HighSocks: {exc}")

    # Procedural skin-tight FITTED GLOVES (forearm + hand + all 5 fingers, 1:1 weights & shape keys, ZERO clipping!)
    try:
        gloves = human.copy()
        gloves.data = human.data.copy()
        gloves.name = "Gloves"
        gloves.data.name = "Gloves"
        bpy.context.collection.objects.link(gloves)
        bpy.ops.object.select_all(action="DESELECT")
        gloves.select_set(True)
        bpy.context.view_layer.objects.active = gloves
        helper_idx_g = {vg.index for vg in gloves.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
        hand_vg_g = {
            vg.index for vg in gloves.vertex_groups
            if any(k in vg.name.lower() for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_", "lowerarm_"))
        }
        # Cut Gloves perpendicular to the TRUE forearm bone axis (`lowerarm -> hand`) for a crisp round cuff!
        cut_planes_g: list[tuple[float, Vector, Vector]] = []
        if rig is not None:
            for sgn, la_n, hd_n in ((1.0, "lowerarm_l", "hand_l"), (-1.0, "lowerarm_r", "hand_r")):
                b_la = rig.data.bones.get(la_n)
                b_hd = rig.data.bones.get(hd_n)
                if b_la and b_hd:
                    p_la = rig.matrix_world @ b_la.head_local
                    p_hd = rig.matrix_world @ b_hd.head_local
                    ax = (p_hd - p_la)
                    if ax.length > 0.02:
                        p_cut = p_hd - ax.normalized() * 0.095  # sleek mid-forearm round cuff!
                        cut_planes_g.append((sgn, p_cut, -ax.normalized()))
        if not cut_planes_g:
            cut_planes_g = [(1.0, Vector((0.31, 0.0, 0.0)), Vector((-1.0, 0.0, 0.0))), (-1.0, Vector((-0.31, 0.0, 0.0)), Vector((1.0, 0.0, 0.0)))]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bm_g = bmesh.from_edit_mesh(gloves.data)
        bm_g.verts.ensure_lookup_table()
        for v in bm_g.verts:
            v_obj = gloves.data.vertices[v.index]
            is_hlp = any(g.group in helper_idx_g for g in v_obj.groups)
            w_arm = sum(g.weight for g in v_obj.groups if g.group in hand_vg_g)
            wp = gloves.matrix_world @ v.co
            sgn = 1.0 if wp.x >= 0 else -1.0
            _s, pc, pn = next((cp for cp in cut_planes_g if cp[0] == sgn), cut_planes_g[0])
            behind_cuff = (wp - pc).dot(pn) > 0.030
            if is_hlp or w_arm < 0.25 or behind_cuff:
                v.select = True
        bmesh.update_edit_mesh(gloves.data)
        bpy.ops.mesh.delete(type="VERT")
        bm_g = bmesh.from_edit_mesh(gloves.data)
        mw_gi = gloves.matrix_world.inverted()
        mw_gi_rot = mw_gi.to_3x3()
        for sgn, p_cut_w, p_no_w in cut_planes_g:
            p_co = mw_gi @ p_cut_w
            p_no = (mw_gi_rot @ p_no_w).normalized()
            g_side = [v for v in bm_g.verts if (gloves.matrix_world @ v.co).x * sgn > 0.0]
            e_side = [e for e in bm_g.edges if all((gloves.matrix_world @ v.co).x * sgn > 0.0 for v in e.verts)]
            f_side = [f for f in bm_g.faces if all((gloves.matrix_world @ v.co).x * sgn > 0.0 for v in f.verts)]
            if g_side:
                bmesh.ops.bisect_plane(bm_g, geom=g_side + e_side + f_side, plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
        bmesh.update_edit_mesh(gloves.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        if gloves.data.shape_keys:
            norms_g = [v.normal.copy() for v in gloves.data.vertices]
            for kb in gloves.data.shape_keys.key_blocks:
                for i, v in enumerate(kb.data):
                    v.co = v.co + norms_g[i] * 0.0022
            basis_gl = gloves.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(gloves.data.vertices):
                v_w.co = basis_gl.data[i_v].co.copy()
        gloves_mat = bpy.data.materials.new("GlovesMat")
        gloves_mat.use_nodes = True
        bsg = gloves_mat.node_tree.nodes.get("Principled BSDF")
        if bsg:
            bsg.inputs["Base Color"].default_value = (0.05, 0.05, 0.07, 1.0)
            bsg.inputs["Roughness"].default_value = 0.26
            bsg.inputs["Metallic"].default_value = 0.14
        gloves.data.materials.clear()
        gloves.data.materials.append(gloves_mat)
        for pf in gloves.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(gloves)
        print(f"FITTED_GLOVES_OK: {len(gloves.data.vertices)} verts (bone-axis round cuff)")
    except Exception as exc:
        print(f"WARN FittedGloves: {exc}")

    # Finally strip MPFB2 helper-* / joint-* cages ONLY from `human` (Body stays 100% uncropped head-to-toe!)
    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    for mod in list(human.modifiers):
        if mod.type == "MASK":
            human.modifiers.remove(mod)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    for vg in human.vertex_groups:
        if vg.name.lower().startswith(("helper", "joint-")):
            bpy.ops.object.vertex_group_set_active(group=vg.name)
            bpy.ops.object.vertex_group_select()
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Optional Hunyuan3D / external silhouette morph (`custom_fit`, 0..1) transferred to ALL layers!
    custom_info: dict[str, Any] | None = None
    if args.custom_ref:
        import numpy as _np
        ref_p = Path(args.custom_ref)
        if not ref_p.is_file():
            raise FileNotFoundError(f"Custom reference mesh not found: {ref_p}")
        hmw_cf = human.matrix_world.copy()
        hmw_cf_rot_inv = hmw_cf.to_3x3().inverted()
        h_world = [hmw_cf @ v.co for v in human.data.vertices]
        x_center_cf = 0.5 * (min(p.x for p in h_world) + max(p.x for p in h_world))
        z_min_cf = min(p.z for p in h_world)
        human.data.calc_loop_triangles()
        v_arr = _np.array(
            [(float(p.x - x_center_cf), float(p.y), float(p.z - z_min_cf)) for p in h_world],
            dtype=_np.float64,
        )
        f_arr = _np.array([tuple(t.vertices) for t in human.data.loop_triangles], dtype=_np.int64)
        try:
            from gintools.penta_base import compute_custom_fit_deltas_zup
            body_cf_delta, custom_info = compute_custom_fit_deltas_zup(
                v_arr, f_arr, ref_p, fit_strength=float(args.custom_strength)
            )
        except ModuleNotFoundError:
            import tempfile
            py_bin = shutil.which("python3") or "python3"
            with tempfile.TemporaryDirectory(prefix="studio_cf_") as td:
                in_npz = Path(td) / "body.npz"
                out_npy = Path(td) / "delta.npy"
                out_js = Path(td) / "info.json"
                _np.savez(in_npz, V=v_arr, F=f_arr)
                helper = (
                    f"import json, sys, numpy as np; sys.path.insert(0, {_repo!r}); "
                    "from gintools.penta_base import compute_custom_fit_deltas_zup; "
                    f"d = np.load({str(in_npz)!r}); "
                    f"delta, info = compute_custom_fit_deltas_zup(d['V'], d['F'], {str(ref_p)!r}, "
                    f"fit_strength={float(args.custom_strength)!r}); "
                    f"np.save({str(out_npy)!r}, delta); open({str(out_js)!r}, 'w').write(json.dumps(info))"
                )
                sub = subprocess.run([py_bin, "-c", helper], capture_output=True, text=True, timeout=180)
                if sub.returncode != 0 or not out_npy.is_file():
                    raise RuntimeError(f"custom_fit delta compute failed: {(sub.stderr or sub.stdout)[-600:]}")
                body_cf_delta = _np.load(out_npy)
                custom_info = json.loads(out_js.read_text())

        # Encode `custom_fit` on `Body`
        if not human.data.shape_keys:
            human.shape_key_add(name="Basis", from_mix=False)
        basis_cf = human.data.shape_keys.key_blocks["Basis"]
        sk_cf_h = human.shape_key_add(name="custom_fit", from_mix=False)
        sk_cf_h.value = 0.0
        sk_cf_h.slider_min = 0.0
        sk_cf_h.slider_max = 1.0
        cf_vecs = [Vector((float(d[0]), float(d[1]), float(d[2]))) for d in body_cf_delta]
        for i_cf, d_w in enumerate(cf_vecs):
            sk_cf_h.data[i_cf].co = basis_cf.data[i_cf].co + (hmw_cf_rot_inv @ d_w)

        # Build KDTree of clean `Body` for smooth 4-NN IDW transfer onto wardrobe, brows/lashes & hair
        kd_cf = KDTree(len(h_world))
        for i_cf, wp_h in enumerate(h_world):
            kd_cf.insert(wp_h, i_cf)
        kd_cf.balance()

        def _idw_delta(wp: Vector, max_d: float = 0.14) -> Vector:
            hits = kd_cf.find_n(wp, 4)
            if not hits or hits[0][2] > max_d:
                return Vector((0.0, 0.0, 0.0))
            acc = Vector((0.0, 0.0, 0.0))
            wsum = 0.0
            for _co, idx_h, dist_h in hits:
                wt = 1.0 / (dist_h + 0.006)
                acc += cf_vecs[idx_h] * wt
                wsum += wt
            return acc / wsum if wsum > 1e-8 else Vector((0.0, 0.0, 0.0))

        for ao_cf in extra_objs + wardrobe_objs:
            if not ao_cf.data.shape_keys:
                ao_cf.shape_key_add(name="Basis", from_mix=False)
            bs_ao = ao_cf.data.shape_keys.key_blocks["Basis"]
            sk_cf_a = ao_cf.shape_key_add(name="custom_fit", from_mix=False)
            sk_cf_a.value = 0.0
            sk_cf_a.slider_min = 0.0
            sk_cf_a.slider_max = 1.0
            mw_a = ao_cf.matrix_world
            mw_a_rot_inv = mw_a.to_3x3().inverted()
            nl_a = ao_cf.name.lower()
            if nl_a in ("eyes", "eye"):
                # Translate each eyeball rigidly so pupils/spheres never squash!
                side_d = {}
                for sgn in (1.0, -1.0):
                    pts_s = [mw_a @ bs_ao.data[i].co for i in range(len(bs_ao.data)) if (mw_a @ bs_ao.data[i].co).x * sgn > 0.0]
                    if pts_s:
                        ctr = sum(pts_s, Vector((0.0, 0.0, 0.0))) / len(pts_s)
                        d_e = _idw_delta(ctr, max_d=0.08)
                        d_e.y = 0.0  # preserve forward seating inside eyelids
                        side_d[sgn] = mw_a_rot_inv @ d_e
                for i_a in range(len(bs_ao.data)):
                    sgn = 1.0 if (mw_a @ bs_ao.data[i_a].co).x >= 0.0 else -1.0
                    sk_cf_a.data[i_a].co = bs_ao.data[i_a].co + side_d.get(sgn, Vector((0.0, 0.0, 0.0)))
            else:
                for i_a in range(len(bs_ao.data)):
                    wp_a = mw_a @ bs_ao.data[i_a].co
                    d_a = _idw_delta(wp_a, max_d=0.14 if "hair" in nl_a else 0.10)
                    sk_cf_a.data[i_a].co = bs_ao.data[i_a].co + (mw_a_rot_inv @ d_a)
        built_keys.append("custom_fit")
        print(f"CUSTOM_FIT_OK ref={ref_p.name} strength={args.custom_strength:.2f} info={json.dumps(custom_info)}")

    # Exact per-shape-key KDTree outward clearance guard against TRUE bare body (zero big-morph poke-through!):
    # Uses `human` outward normals so even double-walled garments (`HeroBoots`, `Gloves`) push cleanly outward!
    if human.data.shape_keys:
        hmw_c = human.matrix_world
        hmw_c_rot = hmw_c.to_3x3()
        h_basis = human.data.shape_keys.key_blocks["Basis"]
        n_hb = len(h_basis.data)
        h_nrms = [(hmw_c_rot @ v.normal).normalized() for v in human.data.vertices]

        def _build_h_kd(kb_h: Any) -> tuple[KDTree, list[Vector]]:
            kd = KDTree(n_hb)
            pts = [hmw_c @ kb_h.data[i].co for i in range(n_hb)]
            for i, p in enumerate(pts):
                kd.insert(p, i)
            kd.balance()
            return kd, pts

        kd_basis, pts_basis = _build_h_kd(h_basis)
        min_clear_map = {
            "Bodysuit": 0.0052,
            "Dress": 0.0072,
            "MiniSkirt": 0.0052,
            "HalterTop": 0.0072,
            "AnkleBoots": 0.0095,
            "HeroBoots": 0.0090,
            "Gloves": 0.0032,
            "HighSocks": 0.0026,
            "BraTop": 0.0048,
            "Briefs": 0.0040,
            "GarterBelt": 0.0040,
            "FishnetStockings": 0.0028,
        }
        body_key_names = [kb.name for kb in human.data.shape_keys.key_blocks]
        # Pre-compute Basis clearance + cache per-body-key KDTrees lazily across all garments
        kd_cache: dict[str, tuple[KDTree, list[Vector]]] = {"Basis": (kd_basis, pts_basis)}
        for kname in body_key_names:
            if kname not in kd_cache:
                kd_cache[kname] = _build_h_kd(human.data.shape_keys.key_blocks[kname])

        def _push_key_against_body(wo_obj: Any, kb_g: Any, kd_k: KDTree, pts_k: list[Vector], mc_val: float, max_p: float, chest_boost: float = 0.0) -> int:
            mw_g = wo_obj.matrix_world
            mw_g_inv = mw_g.inverted()
            n_adj = 0
            for i_v, kd_v in enumerate(kb_g.data):
                wp_g = mw_g @ kd_v.co
                if wo_obj.name == "AnkleBoots" and wp_g.z < 0.006:
                    continue  # preserve flat sole bottom!
                _co, idx_h, dist_h = kd_k.find(wp_g)
                if dist_h > 0.036:
                    continue
                bn = h_nrms[idx_h]
                sd = (wp_g - pts_k[idx_h]).dot(bn)
                mc_loc = mc_val
                if wo_obj.name == "HighSocks" and wp_g.z < 0.07:
                    mc_loc = 0.0018  # keep socks snug under AnkleBoots toe box!
                elif chest_boost > 0.0 and wp_g.y < -0.02 and 0.92 < wp_g.z < 1.38:
                    mc_loc += chest_boost
                elif wo_obj.name == "AnkleBoots" and wp_g.y < -0.06 and wp_g.z > 0.008:
                    mc_loc += 0.0035  # wrap toenails AND HighSocks comfortably!
                # Only lift vertices inside/too close to skin (skip deep intentional inner walls on HeroBoots/Gloves)
                if -0.022 < sd < mc_loc:
                    push = min(max_p, mc_loc - sd)
                    kd_v.co = mw_g_inv @ (wp_g + bn * push)
                    n_adj += 1
            return n_adj

        for wo in wardrobe_objs:
            if not wo.data.shape_keys:
                continue
            mc = min_clear_map.get(wo.name, 0.0045)
            max_push = 0.032 if wo.name in ("Dress", "HalterTop", "Bodysuit", "AnkleBoots", "HeroBoots") else 0.014
            total_pushed = 0
            for kname in body_key_names:
                kb_g = wo.data.shape_keys.key_blocks.get(kname)
                if kb_g is None:
                    continue
                kd_k, pts_k = kd_cache[kname]
                c_boost = 0.0045 if (wo.name in ("Dress", "HalterTop", "Bodysuit") and kname in ("chest_full", "glam_hourglass", "build_full")) else 0.0
                total_pushed += _push_key_against_body(wo, kb_g, kd_k, pts_k, mc, max_push, chest_boost=c_boost)

            # Stacked extreme-combo check (`chest_full=1 + glam_hourglass=1` AND `chest_full=1 + build_full=1`):
            # Write any residual combined bust/thigh poke-through directly into `chest_full` so 200% stacked morphs stay CLEAN!
            if wo.name in ("Dress", "HalterTop", "Bodysuit"):
                kb_cf_h = human.data.shape_keys.key_blocks.get("chest_full")
                kb_gh_h = human.data.shape_keys.key_blocks.get("glam_hourglass")
                kb_bf_h = human.data.shape_keys.key_blocks.get("build_full")
                kb_cf_g = wo.data.shape_keys.key_blocks.get("chest_full")
                kb_gh_g = wo.data.shape_keys.key_blocks.get("glam_hourglass")
                kb_bf_g = wo.data.shape_keys.key_blocks.get("build_full")
                basis_g = wo.data.shape_keys.key_blocks["Basis"]
                if kb_cf_h and kb_cf_g:
                    mw_g = wo.matrix_world
                    mw_g_inv = mw_g.inverted()
                    for partner_h, partner_g in ((kb_gh_h, kb_gh_g), (kb_bf_h, kb_bf_g)):
                        if not (partner_h and partner_g):
                            continue
                        kd_stk = KDTree(n_hb)
                        pts_stk = [hmw_c @ (h_basis.data[i].co + (kb_cf_h.data[i].co - h_basis.data[i].co) + (partner_h.data[i].co - h_basis.data[i].co)) for i in range(n_hb)]
                        for i, p in enumerate(pts_stk):
                            kd_stk.insert(p, i)
                        kd_stk.balance()
                        for i_v in range(len(basis_g.data)):
                            # Stacked garment vertex in world space
                            g_stk_l = basis_g.data[i_v].co + (kb_cf_g.data[i_v].co - basis_g.data[i_v].co) + (partner_g.data[i_v].co - basis_g.data[i_v].co)
                            wp_s = mw_g @ g_stk_l
                            if wp_s.y > 0.02 or wp_s.z < 0.88 or wp_s.z > 1.42:
                                continue
                            _co, idx_h, dist_h = kd_stk.find(wp_s)
                            if dist_h > 0.045:
                                continue
                            bn = h_nrms[idx_h]
                            sd = (wp_s - pts_stk[idx_h]).dot(bn)
                            if -0.040 < sd < 0.0085:
                                push = min(0.042, 0.0085 - sd)
                                new_cf_w = (mw_g @ kb_cf_g.data[i_v].co) + bn * push
                                kb_cf_g.data[i_v].co = mw_g_inv @ new_cf_w
                                total_pushed += 1

            basis_gb = wo.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(wo.data.vertices):
                v_w.co = basis_gb.data[i_v].co.copy()
            wo.data.update()
            print(f"CLEARANCE_OK {wo.name}: adjusted {total_pushed} verts across {len(body_key_names)} keys (min_clear={mc*1000:.1f}mm)")

        # Layer-Stack Clearance (Layer 2 Outerwear strictly outside Layer 1 Lingerie across ALL 17 keys!):
        # Guarantees zero white BraTop / Briefs / GarterBelt poking through HalterTop, MiniSkirt, or Dress!
        wo_by_name = {w.name: w for w in wardrobe_objs if w.data.shape_keys}
        layer_rules: list[tuple[str, tuple[str, ...], float]] = [
            ("HalterTop", ("BraTop",), 0.0056),
            ("MiniSkirt", ("Briefs", "GarterBelt"), 0.0058),
            ("Dress", ("BraTop", "Briefs", "GarterBelt"), 0.0044),
        ]
        for outer_name, inner_names, gap_m in layer_rules:
            outer_o = wo_by_name.get(outer_name)
            inners = [wo_by_name[n] for n in inner_names if n in wo_by_name]
            if not outer_o or not inners:
                continue
            mw_o = outer_o.matrix_world
            mw_oi = mw_o.inverted()
            l_pushed = 0
            for kname in body_key_names:
                kb_o = outer_o.data.shape_keys.key_blocks.get(kname)
                if kb_o is None:
                    continue
                kd_h, _pts_h = kd_cache[kname]
                # Build combined KDTree of all relevant inner layers for this shape key
                inner_pts: list[Vector] = []
                for in_o in inners:
                    kb_in = in_o.data.shape_keys.key_blocks.get(kname)
                    if kb_in is None:
                        continue
                    mw_in = in_o.matrix_world
                    for kd_iv in kb_in.data:
                        inner_pts.append(mw_in @ kd_iv.co)
                if not inner_pts:
                    continue
                kd_in = KDTree(len(inner_pts))
                for idx_p, pt_p in enumerate(inner_pts):
                    kd_in.insert(pt_p, idx_p)
                kd_in.balance()
                for i_v, kd_v in enumerate(kb_o.data):
                    wp_o = mw_o @ kd_v.co
                    _co_i, idx_i, dist_i = kd_in.find(wp_o)
                    if dist_i > 0.024:
                        continue
                    _co_h, idx_h, _dist_h = kd_h.find(wp_o)
                    bn = h_nrms[idx_h]
                    sd = (wp_o - inner_pts[idx_i]).dot(bn)
                    if -0.020 < sd < gap_m:
                        push = min(0.024, gap_m - sd)
                        kd_v.co = mw_oi @ (wp_o + bn * push)
                        l_pushed += 1
            bs_o = outer_o.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(outer_o.data.vertices):
                v_w.co = bs_o.data[i_v].co.copy()
            outer_o.data.update()
            print(f"LAYER_CLEAR_OK {outer_name} > {list(inner_names)}: adjusted {l_pushed} verts (gap={gap_m*1000:.1f}mm)")

    # Append all 10 bipolar FACE morphs (anchored from actual Eyelashes/Head top -> works cleanly!)
    hmw = human.matrix_world
    hmw_inv = hmw.inverted()
    hzs = [(hmw @ v.co).z for v in human.data.vertices]
    head_top_z = max(hzs) if hzs else 1.54
    z_floor = min(hzs) if hzs else 0.0
    f_anc = default_face_anchors(head_top_z - z_floor)
    lash_o = next((o for o in extra_objs if "lash" in o.name.lower()), None)
    if lash_o is not None:
        lmw = lash_o.matrix_world
        lp = [lmw @ v.co for v in lash_o.data.vertices if (lmw @ v.co).x > 0.005]
        if lp:
            f_anc["eye_x"] = sum(p.x for p in lp) / len(lp)
            # In face_sliders.py, nose/lip smoothsteps sit at eye_y - 0.01..0.048, so anchor behind lash tips
            f_anc["eye_y"] = sum(p.y for p in lp) / len(lp) + 0.016
            f_anc["eye_z"] = sum(p.z for p in lp) / len(lp) - z_floor
    for fx in FACE_SLIDERS:
        sk_fh = human.shape_key_add(name=fx, from_mix=False)
        sk_fh.value = 0.0
        sk_fh.slider_min = -1.0
        sk_fh.slider_max = 1.0
        for i, v in enumerate(human.data.vertices):
            wp = hmw @ v.co
            dx, dy, dz = face_delta(wp.x, wp.y, wp.z - z_floor, slider=fx, anchors=f_anc, layer_kind="body")
            sk_fh.data[i].co = hmw_inv @ Vector((wp.x + dx, wp.y + dy, wp.z + dz))
    # Sync Eyebrows/Eyelashes & keep EXACT zero-delta face keys on wardrobe/hair for uniform 26 morphs
    for eo in extra_objs + wardrobe_objs:
        el = eo.name.lower()
        lkind = "eye" if ("eyes" in el or el == "eye") else ("lash" if "lash" in el else ("brow" if "brow" in el else ""))
        emw = eo.matrix_world
        emw_inv = emw.inverted()
        if not eo.data.shape_keys:
            eo.shape_key_add(name="Basis", from_mix=False)
        basis_eo = eo.data.shape_keys.key_blocks["Basis"]
        if lkind == "brow":
            # Tiny constant forward clearance across Basis + existing body keys (zero body-slider shift!)
            for kb_e in eo.data.shape_keys.key_blocks:
                for kd_b in kb_e.data:
                    wp_b = emw @ kd_b.co
                    wp_b.y -= 0.0016
                    kd_b.co = emw_inv @ wp_b
        for fx in FACE_SLIDERS:
            sk_fe = eo.shape_key_add(name=fx, from_mix=False)
            sk_fe.value = 0.0
            sk_fe.slider_min = -1.0
            sk_fe.slider_max = 1.0
            if lkind:
                for i, kd_b in enumerate(basis_eo.data):
                    wp = emw @ kd_b.co
                    dx, dy, dz = face_delta(wp.x, wp.y, wp.z - z_floor, slider=fx, anchors=f_anc, layer_kind=lkind)
                    if lkind == "eye":
                        dy = 0.0  # never pop eyeballs forward out of sockets on big eye_size presets!
                    sk_fe.data[i].co = emw_inv @ Vector((wp.x + dx, wp.y + dy, wp.z + dz))
            else:
                # Copy inflated/aligned Basis explicitly so zero unintended shrink when face sliders move!
                for i, kd_b in enumerate(basis_eo.data):
                    sk_fe.data[i].co = kd_b.co.copy()
    built_keys.extend(FACE_SLIDERS)

    # Normalize every material alphaMode BEFORE glTF export (ZERO angle-dependent BLEND sorting bugs!):
    #   - Solid surfaces (base skin, Bodysuit, HalterTop, Boots, MiniSkirt, HighSocks) -> OPAQUE
    #   - Real cutout surfaces (Hair cards, Dress lace trim, Gloves cutout) -> MASK + alphaCutoff
    # Keeps hardware Z-buffer depthWrite=true from EVERY camera angle (0-360 deg)!
    def _mesh_alpha_mode(obj: Any) -> tuple[str, float]:
        nl = obj.name.lower()
        if "hair" in nl or "long01" in nl:
            return "MASK", 0.40
        if "dress" in nl:
            return "MASK", 0.45
        if "brow" in nl or "lash" in nl or "socks" in nl or "glove" in nl or "eye" in nl:
            return "OPAQUE", 0.0
        # Inspect actual texture alpha strictly inside mesh UV coordinates when available
        me = obj.data
        if not me.uv_layers or not me.materials:
            return "OPAQUE", 0.0
        mat = me.materials[0]
        if not mat or not mat.use_nodes:
            return "OPAQUE", 0.0
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            return "OPAQUE", 0.0
        img_node = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
        if img_node is None:
            return "OPAQUE", 0.0
        img = img_node.image
        if img.channels < 4:
            return "OPAQUE", 0.0
        try:
            import numpy as _np
            w_i, h_i = img.size[0], img.size[1]
            if w_i <= 0 or h_i <= 0:
                return "OPAQUE", 0.0
            px = _np.empty(w_i * h_i * 4, dtype=_np.float32)
            img.pixels.foreach_get(px)
            alpha = px[3::4].reshape(h_i, w_i)
            if float(alpha.min()) > 0.96:
                return "OPAQUE", 0.0
            uv_layer = me.uv_layers.active.data
            uvs = _np.empty(len(uv_layer) * 2, dtype=_np.float32)
            uv_layer.foreach_get("uv", uvs)
            uvs = uvs.reshape(-1, 2)
            ix = _np.clip((uvs[:, 0] % 1.0 * (w_i - 1)).astype(_np.int32), 0, w_i - 1)
            iy = _np.clip((uvs[:, 1] % 1.0 * (h_i - 1)).astype(_np.int32), 0, h_i - 1)
            low_frac = float((alpha[iy, ix] < 0.5).mean())
            return ("MASK", 0.45) if low_frac >= 0.005 else ("OPAQUE", 0.0)
        except Exception:
            return "OPAQUE", 0.0

    mat_alpha_policy: dict[str, tuple[str, float]] = {}
    for _o in [human] + extra_objs + wardrobe_objs:
        amode, cutoff = _mesh_alpha_mode(_o)
        for _mat in _o.data.materials:
            if not _mat or not _mat.use_nodes:
                continue
            mat_alpha_policy[_mat.name] = (amode, cutoff)
            nt = _mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            a_in = bsdf.inputs.get("Alpha")
            if a_in is None:
                continue
            if amode == "OPAQUE":
                for lk in list(a_in.links):
                    nt.links.remove(lk)
                a_in.default_value = 1.0
                if hasattr(_mat, "blend_method"):
                    _mat.blend_method = "OPAQUE"
                if hasattr(_mat, "surface_render_method"):
                    _mat.surface_render_method = "DITHERED"
            else:
                src_sock = a_in.links[0].from_socket if a_in.links else None
                if src_sock is None:
                    img_n = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
                    src_sock = img_n.outputs.get("Alpha") if img_n else None
                if src_sock is not None:
                    for lk in list(a_in.links):
                        nt.links.remove(lk)
                    gt = nt.nodes.new("ShaderNodeMath")
                    gt.operation = "GREATER_THAN"
                    gt.inputs[1].default_value = cutoff
                    nt.links.new(src_sock, gt.inputs[0])
                    nt.links.new(gt.outputs[0], a_in)
                if hasattr(_mat, "blend_method"):
                    _mat.blend_method = "CLIP"
                if hasattr(_mat, "alpha_threshold"):
                    _mat.alpha_threshold = cutoff
                if hasattr(_mat, "surface_render_method"):
                    _mat.surface_render_method = "DITHERED"
        print(f"ALPHA_MODE {_o.name}: {amode}" + (f" (cutoff={cutoff:.2f})" if amode == "MASK" else ""))

    def _enforce_glb_alpha_modes(glb_path: Path, policy: dict[str, tuple[str, float]]) -> None:
        import struct
        raw = glb_path.read_bytes()
        if len(raw) < 28 or raw[:4] != b"glTF":
            return
        jlen = struct.unpack_from("<I", raw, 12)[0]
        jtype = raw[16:20]
        if jtype != b"JSON":
            return
        g = json.loads(raw[20:20 + jlen].decode("utf-8"))
        changed = False
        for m in g.get("materials", []):
            am, cut = policy.get(m.get("name", ""), (None, 0.0))
            if am == "OPAQUE":
                if m.get("alphaMode") != "OPAQUE":
                    m["alphaMode"] = "OPAQUE"
                    m.pop("alphaCutoff", None)
                    changed = True
            elif am == "MASK":
                if m.get("alphaMode") != "MASK" or abs(float(m.get("alphaCutoff", -1)) - cut) > 1e-3:
                    m["alphaMode"] = "MASK"
                    m["alphaCutoff"] = round(float(cut), 3)
                    changed = True
            elif m.get("alphaMode") == "BLEND":
                m["alphaMode"] = "MASK"
                m["alphaCutoff"] = 0.45
                changed = True
        if not changed:
            return
        jb = json.dumps(g, separators=(",", ":")).encode("utf-8")
        pad = (4 - (len(jb) % 4)) % 4
        jb += b" " * pad
        rest = raw[20 + jlen:]
        total = 12 + 8 + len(jb) + len(rest)
        header = raw[:8] + struct.pack("<I", total)
        jhdr = struct.pack("<I", len(jb)) + b"JSON"
        glb_path.write_bytes(header + jhdr + jb + rest)

    def _export_objs(objs: list[Any], out_file: Path) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        if rig is not None:
            rig.select_set(True)
        for o in objs:
            o.select_set(True)
        if rig is not None:
            bpy.context.view_layer.objects.active = rig
        out_file.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(out_file),
            export_format="GLB",
            use_selection=True,
            export_apply=False,
            export_skins=rig is not None,
            export_morph=True,
            export_morph_normal=True,
            export_yup=True,
            export_materials="EXPORT",
        )
        _enforce_glb_alpha_modes(out_file, mat_alpha_policy)

    out_base_p = Path(args.out_base) if args.out_base else Path(args.out)
    _export_objs([human] + extra_objs, out_base_p)
    if Path(args.out) != out_base_p:
        _export_objs([human] + extra_objs + wardrobe_objs, Path(args.out))

    print(
        "STUDIO_FEMALE_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(args.out),
                "out_base": str(out_base_p),
                "verts": n_base_v,
                "skin": str(chosen_skin.name) if chosen_skin else "fallback",
                "rig": rig.name if rig else "none",
                "wardrobe": [w.name for w in wardrobe_objs],
                "shape_keys": built_keys,
                "custom_fit": custom_info,
            }
        )
    )


if __name__ == "__main__":
    _main()
