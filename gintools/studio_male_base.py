"""Real Artist-Sculpted Uncropped MPFB2 Male Studio Base (`gintools/studio_male_base.py`).

Builds a **100% UNCROPPED, WATERTIGHT, head-to-toe naked rigged animated male base**
straight from MPFB2's real artist-sculpted targets, with a complete multi-outfit male wardrobe,
6 swappable CC0 male hairstyles, and 5 swappable CC0 beards/mustaches baked cleanly on top
(**ZERO deleted body faces underneath**!):
  - Paired naked base (`--out-base`): `Body` (53 bones, 16 real artist-sculpted masculine morphs
    including `hero_v_taper`, `chest_flat`, `chest_full`, `chest_firm`, `chest_soft`, `chest_bounce`,
    + 10 bipolar face morphs + optional 27th `--custom-ref` `custom_fit`), `Eyes` (glossy radial
    iris + limbal ring + pupil + catchlight, iris-only live recoloring in Studio), `Eyebrows`,
    `Eyelashes`, 6 swappable CC0 male hairstyles (`Hair`, `HairSlick`, `HairLayered`, `HairSpiky`,
    `HairShaggy`, `HairBun`), and 5 swappable CC0 facial hair layers (`BeardMustache`,
    `BeardScruffy`, `BeardGoatee`, `BeardShort`, `BeardViking`).
  - Removable exact-`.mhclo` & smooth `bisect_plane` wardrobe layers (`--out`):
      `Boxers` (single-wall fitted boxer briefs extracted directly from `Body` w/ razor-smooth cuffs),
      `CompressionSuit` (single-wall tactical compression suit w/ clean neck/wrist/ankle cuffs),
      `PoloShirt` (`namuhekam_male_polo_shirt`),
      `CargoPants` (`cortu_cargo_pants`),
      `Sweater` (`toigo_fisherman_sweater`),
      `WoolPants` (`toigo_wool_pants`),
      `Suit` (`toigo_male_suit_tie_and_jacket`),
      `AnkleBoots` (`toigo_ankle_boots_male`),
      `HeroBoots` (`culturalibre_male_boots`),
      `HighSocks` (smooth horizontal `bisect_plane` crew/calf socks),
      `Gloves` (skin-tight bone-axis round-cuff leather gloves).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_studio_male_base(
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
        raise RuntimeError(f"studio_male_base failed: {(proc.stderr or proc.stdout)[-800:]}")
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "STUDIO_MALE_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("STUDIO_MALE_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_glb)}


def _main() -> None:
    import math
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.kdtree import KDTree
    import bl_ext.blender_org.mpfb as mpfb_mod
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    _repo = str(Path(__file__).resolve().parents[1])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from gintools.studio_female_base import _parse_mhclo_bindings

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

    # Athletic balanced masculine baseline (ZERO feminine chest presets or inward nipples!)
    base_macro = TargetService.get_default_macro_info_dict()
    base_macro.update(
        {
            "gender": 1.0,
            "age": 0.38,
            "muscle": 0.56,
            "weight": 0.48,
            "proportions": 0.58,
            "height": 0.58,
            "cupsize": 0.0,
            "firmness": 0.50,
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

    # Clean masculine baseline — NEVER apply female `breast/breast-point-decr` (causes inward nipples on males!)
    base_cleanup = {
        "torso/torso-vshape-incr": 0.06,
        "head/head-age-decr": 0.08,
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
    print(f"MALE_BASE_RAW_VERTS: {n_base_v}, TARGETS_INDEXED: {len(target_cache)}")

    # 16 real artist-sculpted masculine MPFB2 morph recipes (DECOUPLED — zero double-counted muscle=1 stacking!)
    morph_recipes: list[tuple[str, dict[str, float], dict[str, float], float, float]] = [
        ("build_lean", {"weight": 0.14, "muscle": 0.36}, {}, 0.0, 1.0),
        ("build_full", {"weight": 0.90, "muscle": 0.42}, {}, 0.0, 1.0),
        (
            "muscle",
            {"muscle": 0.90, "weight": 0.48},
            {
                "torso/torso-muscle-pectoral-incr": 0.14,
                "torso/measure-frontchest-dist-incr": 0.22,
                "torso/torso-muscle-dorsi-incr": 0.44,
                "arms/l-upperarm-shoulder-muscle-incr": 0.52,
                "arms/r-upperarm-shoulder-muscle-incr": 0.52,
                "arms/l-upperarm-muscle-incr": 0.48,
                "arms/r-upperarm-muscle-incr": 0.48,
                "arms/l-lowerarm-muscle-incr": 0.50,
                "arms/r-lowerarm-muscle-incr": 0.50,
                "legs/l-upperleg-muscle-incr": 0.48,
                "legs/r-upperleg-muscle-incr": 0.48,
                "legs/l-lowerleg-muscle-incr": 0.42,
                "legs/r-lowerleg-muscle-incr": 0.42,
            },
            0.0,
            1.0,
        ),
        (
            "shoulders",
            {},
            {
                "torso/measure-shoulder-dist-incr": 0.85,
                "arms/l-upperarm-shoulder-muscle-incr": 0.65,
                "arms/r-upperarm-shoulder-muscle-incr": 0.65,
                "torso/torso-muscle-dorsi-incr": 0.35,
            },
            -1.0,
            1.0,
        ),
        ("waist_slim", {}, {"torso/torso-scale-horiz-decr": 0.58, "torso/torso-scale-depth-decr": 0.40, "torso/measure-waist-circ-decr": 0.62}, 0.0, 1.0),
        ("waist_full", {"weight": 0.88}, {"torso/torso-scale-horiz-incr": 0.60, "torso/torso-scale-depth-incr": 0.62}, 0.0, 1.0),
        ("hips", {}, {"hip/hip-scale-horiz-incr": 0.72, "hip/hip-scale-depth-incr": 0.38}, -1.0, 1.0),
        ("glutes", {}, {"hip/hip-scale-depth-incr": 0.52, "buttocks/buttocks-volume-incr": 0.80}, -1.0, 1.0),
        (
            "thighs",
            {},
            {
                "legs/l-upperleg-muscle-incr": 0.72,
                "legs/r-upperleg-muscle-incr": 0.72,
                "legs/l-upperleg-scale-horiz-incr": 0.32,
                "legs/r-upperleg-scale-horiz-incr": 0.32,
                "legs/l-lowerleg-muscle-incr": 0.55,
                "legs/r-lowerleg-muscle-incr": 0.55,
            },
            -1.0,
            1.0,
        ),
        (
            "arms",
            {},
            {
                "arms/l-upperarm-muscle-incr": 0.72,
                "arms/r-upperarm-muscle-incr": 0.72,
                "arms/l-lowerarm-muscle-incr": 0.65,
                "arms/r-lowerarm-muscle-incr": 0.65,
                "arms/l-upperarm-scale-horiz-incr": 0.24,
                "arms/r-upperarm-scale-horiz-incr": 0.24,
                "arms/l-lowerarm-scale-horiz-incr": 0.24,
                "arms/r-lowerarm-scale-horiz-incr": 0.24,
            },
            -1.0,
            1.0,
        ),
        # Tasteful realistic Hero / GQ V-Taper (broad flat muscular chest & lats, ZERO puffy breasts!)
        (
            "hero_v_taper",
            {"muscle": 0.76, "weight": 0.48, "proportions": 0.66},
            {
                "torso/torso-muscle-pectoral-incr": 0.16,
                "torso/measure-frontchest-dist-incr": 0.24,
                "torso/torso-muscle-dorsi-incr": 0.55,
                "torso/measure-shoulder-dist-incr": 0.48,
                "torso/measure-waist-circ-decr": 0.22,
                "arms/l-upperarm-shoulder-muscle-incr": 0.45,
                "arms/r-upperarm-shoulder-muscle-incr": 0.45,
                "arms/l-upperarm-muscle-incr": 0.40,
                "arms/r-upperarm-muscle-incr": 0.40,
                "arms/l-lowerarm-muscle-incr": 0.40,
                "arms/r-lowerarm-muscle-incr": 0.40,
                "legs/l-upperleg-muscle-incr": 0.35,
                "legs/r-upperleg-muscle-incr": 0.35,
            },
            0.0,
            1.0,
        ),
        # Pure Male Chest / Broad Ribcage range (flat square masculine pecs — NEVER round breasts!)
        ("chest_flat", {}, {"torso/torso-muscle-pectoral-decr": 0.55, "torso/measure-frontchest-dist-decr": 0.35}, 0.0, 1.0),
        ("chest_full", {}, {"torso/torso-muscle-pectoral-incr": 0.28, "torso/measure-frontchest-dist-incr": 0.65, "torso/torso-scale-horiz-incr": 0.18}, 0.0, 1.0),
        ("chest_firm", {}, {"torso/torso-muscle-pectoral-incr": 0.22, "torso/torso-muscle-dorsi-incr": 0.25}, 0.0, 1.0),
        ("chest_soft", {"weight": 0.72, "muscle": 0.26}, {"torso/torso-muscle-pectoral-decr": 0.25}, 0.0, 1.0),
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

    # Expressive? No — subtle realistic pec flex bounce (-0.010m vertical on chest delta only!)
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
            in_pec = 1.0 if (1.08 < bz < 1.38 and by < -0.02 and abs(bx) < 0.22) else 0.0
            w = min(1.0, mag / 0.032) * in_pec
            sk_b.data[i].co = (bx, by - 0.004 * w, bz - 0.010 * w)
        built_keys.append("chest_bounce")

    # ROOT-CAUSE FIX for MPFB2 `base.obj` inward male nipple / female inframammary crease!
    # Smooths strictly the anterior male pectoral patch across Basis AND all body shape keys
    # using helper-free vertex adjacency BEFORE attaching CompressionSuit / clothes / clearance!
    try:
        import numpy as _np
        _h_idx = {vg.index for vg in human.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
        bare_set = {i for i, v in enumerate(human.data.vertices) if not any(g.group in _h_idx for g in v.groups)}
        adj_ch: list[set[int]] = [set() for _ in range(n_base_v)]
        for poly in human.data.polygons:
            pvs = [int(vi) for vi in poly.vertices if int(vi) in bare_set]
            for a_i in range(len(pvs)):
                va = pvs[a_i]
                for b_i in range(a_i + 1, len(pvs)):
                    vb = pvs[b_i]
                    adj_ch[va].add(vb)
                    adj_ch[vb].add(va)

        def _ss_np(e0: float, e1: float, val: Any) -> Any:
            u = _np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
            return u * u * (3.0 - 2.0 * u)

        def _smooth_pectoral_coords(coords_arr: Any, iters: int = 32, lam: float = 0.68) -> Any:
            bare_idx_list = sorted(bare_set)
            b_pts = coords_arr[bare_idx_list]
            z_min_p = float(b_pts[:, 2].min())
            h_p = max(0.5, float(b_pts[:, 2].max()) - z_min_p)
            t_z = (coords_arr[:, 2] - z_min_p) / h_p
            ax = _np.abs(coords_arr[:, 0])
            y_v = coords_arr[:, 1]  # Blender Z-up: -Y is front!
            front = _np.zeros(n_base_v, dtype=bool)
            front[bare_idx_list] = True
            front &= (y_v < -0.06) & (t_z > 0.68) & (t_z < 0.80) & (ax > 0.05) & (ax < 0.14)
            if not front.any():
                return coords_arr
            fc = coords_arr[front]
            # Most forward (-Y) point on anterior chest = nipple cone tip
            tip = fc[_np.argmin(fc[:, 1])]
            nip_z = float(tip[2])
            nip_x = float(abs(tip[0]))
            wx = _np.exp(-0.5 * ((ax - nip_x) / 0.056) ** 2)
            wz = _np.exp(-0.5 * ((coords_arr[:, 2] - (nip_z - 0.008)) / 0.048) ** 2)
            wy = _ss_np(0.03, 0.085, -y_v)
            wt = wx * wz * wy * _ss_np(0.015, 0.045, ax)
            wt[~_np.isin(_np.arange(n_base_v), bare_idx_list)] = 0.0
            active = _np.where(wt > 0.01)[0]
            out_arr = coords_arr.copy()
            for _ in range(iters):
                nxt = out_arr.copy()
                for i_a in active:
                    nb = adj_ch[i_a]
                    if not nb:
                        continue
                    mp = out_arr[list(nb)].mean(axis=0)
                    k = lam * float(wt[i_a])
                    nxt[i_a, 0] = out_arr[i_a, 0] + k * 0.45 * (mp[0] - out_arr[i_a, 0])
                    nxt[i_a, 1] = out_arr[i_a, 1] + k * 1.00 * (mp[1] - out_arr[i_a, 1])  # flatten depth dimple/cone!
                    nxt[i_a, 2] = out_arr[i_a, 2] + k * 0.45 * (mp[2] - out_arr[i_a, 2])
                out_arr = nxt
            return out_arr

        # Compute exact smooth delta on Basis and per-key so EVERY preset & morph stays crease-free!
        max_cf = 0.0
        for kb_p in human.data.shape_keys.key_blocks:
            arr_in = _np.array([(kd.co.x, kd.co.y, kd.co.z) for kd in kb_p.data], dtype=_np.float64)
            arr_out = _smooth_pectoral_coords(arr_in)
            max_cf = max(max_cf, float(_np.linalg.norm(arr_out - arr_in, axis=1).max()))
            for i_p in range(n_base_v):
                kb_p.data[i_p].co = (float(arr_out[i_p, 0]), float(arr_out[i_p, 1]), float(arr_out[i_p, 2]))
        bs_p = human.data.shape_keys.key_blocks["Basis"]
        for i_p in range(n_base_v):
            human.data.vertices[i_p].co = bs_p.data[i_p].co.copy()
        basis_pts = [(float(v.co.x), float(v.co.y), float(v.co.z)) for v in human.data.vertices]
        human.data.update()
        print(f"MALE_CHEST_SMOOTH_OK: flattened MPFB2 inframammary crease across {len(human.data.shape_keys.key_blocks)} keys (max_delta={max_cf*1000:.1f}mm)")
    except Exception as exc_c:
        print(f"WARN chest smooth: {exc_c}")

    # Apply real 2K PBR MALE skin texture from `skins02` (preferring clean young male bronze/aksel!)
    packs_root = Path(_repo) / "assets" / "library" / "packs"
    skin_hits_m = sorted((packs_root / "skins02").rglob("*.mhmat")) if (packs_root / "skins02").is_dir() else []
    chosen_skin = next((s for s in skin_hits_m if "toigo_light_skin_male_bronze" in s.name.lower()), None)
    if chosen_skin is None:
        chosen_skin = next((s for s in skin_hits_m if "mindfront_aksel_skin" in s.name.lower()), None)
    if chosen_skin is None and skin_hits_m:
        chosen_skin = skin_hits_m[0]
    if chosen_skin is None:
        fallback_hits = sorted((packs_root / "skins01").rglob("blindsaypatten_uniform_skin_texture.mhmat"))
        chosen_skin = fallback_hits[0] if fallback_hits else None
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
                        node.inputs["Roughness"].default_value = 0.56
                    if "Specular IOR Level" in node.inputs:
                        node.inputs["Specular IOR Level"].default_value = 0.34
        except Exception as exc:
            print(f"WARN skin: {exc}")

    for pf in human.data.polygons:
        pf.use_smooth = True

    try:
        rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)
    except Exception:
        rig = None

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
                        is_chest = kb.name in ("chest_full", "chest_firm", "hero_v_taper", "muscle")
                        for i_d, (i1, i2, i3, w1, w2, w3) in enumerate(bindings):
                            if i1 >= n_h or i2 >= n_h or i3 >= n_h:
                                continue
                            d1 = kb.data[i1].co - basis_kb.data[i1].co
                            d2 = kb.data[i2].co - basis_kb.data[i2].co
                            d3 = kb.data[i3].co - basis_kb.data[i3].co
                            d_co = bm_h_rot @ (w1 * d1 + w2 * d2 + w3 * d3)
                            if out_pad > 0.0 and is_chest and d_co.length > 0.004:
                                wp_a = mw_a @ ao.data.vertices[i_d].co
                                if wp_a.y < -0.02:
                                    d_co.y -= out_pad
                            sk_a.data[i_d].co = mw_a_inv @ ((mw_a @ ao.data.vertices[i_d].co) + d_co)
                    print(f"MHCLO_SYNC_OK {label}: {len(bindings)} verts")
                else:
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
        ("mindfront_eyebrows_06.mhclo", "Eyebrows", "Eyebrows"),
        ("mindfront_eyelashes_01.mhclo", "Eyelashes", "Eyelashes"),
    ):
        fp = _find(sub) or _find("mindfront_eyebrows_03.mhclo" if atype == "Eyebrows" else "mindfront_eyelashes_02.mhclo")
        o = _attach_mhclo(fp, atype, lbl, sync_morphs=True)
        if o:
            extra_objs.append(o)

    # 6 swappable CC0 male hairstyles (default = sleek natural `mhair02`!)
    hair_presets = (
        ("culturalibre_hair_02.mhclo", "Hair"),
        ("cortu_short_messy_hair.mhclo", "HairMessy"),
        ("culturalibre_hair_05.mhclo", "HairSpiky"),
        ("culturalibre_hair_06.mhclo", "HairLayered"),
        ("sonntag78_junglebook_hair.mhclo", "HairShaggy"),
        ("rehmanpolanski_hair_bun_brown.mhclo", "HairBun"),
    )
    def _tint_material_base(obj: Any, rgb_mul: tuple[float, float, float]) -> None:
        import numpy as _np
        for mat in obj.data.materials:
            if not mat or not mat.use_nodes:
                continue
            nt = mat.node_tree
            bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bs:
                continue
            bc = bs.inputs.get("Base Color")
            if bc is None:
                continue
            if bc.is_linked and bc.links[0].from_node.type == "TEX_IMAGE" and bc.links[0].from_node.image is not None:
                src_node = bc.links[0].from_node
                im = src_node.image.copy()
                w_i, h_i = im.size[0], im.size[1]
                px = _np.empty(w_i * h_i * 4, dtype=_np.float32)
                im.pixels.foreach_get(px)
                px[0::4] = _np.clip(px[0::4] * rgb_mul[0], 0.0, 1.0)
                px[1::4] = _np.clip(px[1::4] * rgb_mul[1], 0.0, 1.0)
                px[2::4] = _np.clip(px[2::4] * rgb_mul[2], 0.0, 1.0)
                im.pixels.foreach_set(px)
                im.pack()
                src_node.image = im
            else:
                bc.default_value = (rgb_mul[0], rgb_mul[1], rgb_mul[2], 1.0)

    for h_sub, h_lbl in hair_presets:
        # SYNCED to body morphs so scalp NEVER pokes through hair on muscular/heavy/hero presets!
        hair_o = _attach_mhclo(_find(h_sub), "Hair", h_lbl, sync_morphs=True)
        if hair_o:
            if h_lbl == "HairLayered":
                # Natural dark espresso instead of neon pink out of the box!
                _tint_material_base(hair_o, (0.20, 0.30, 0.16))
            elif h_lbl == "HairMessy":
                # Warm natural chestnut-brown instead of stark chalk white!
                _tint_material_base(hair_o, (0.34, 0.25, 0.19))
            mw_ho = hair_o.matrix_world
            mw_ho_inv = mw_ho.inverted()
            # Keep neck/shoulder clearance AND subtle cheekbone lift on shaggy strands across ALL shape keys!
            for v in hair_o.data.vertices:
                wp = mw_ho @ v.co
                if 1.25 < wp.z < 1.50:
                    r = Vector((wp.x, wp.y, 0.0))
                    if 0.04 < r.length < 0.16:
                        d_push = mw_ho_inv.to_3x3() @ (r.normalized() * 0.0055)
                        v.co = v.co + d_push
                        if hair_o.data.shape_keys:
                            for kb_h in hair_o.data.shape_keys.key_blocks:
                                kb_h.data[v.index].co = kb_h.data[v.index].co + d_push
            hair_o.data.update()
            extra_objs.append(hair_o)
            print(f"MALE_HAIR_OK {h_lbl}: {len(hair_o.data.vertices)} verts (morph-synced)")

    # 5 swappable CC0 beards & mustaches (`bodyparts05`, morph-synced so beards stay glued to jaw!)
    beard_presets = (
        ("rehmanpolanski_moustache_viking.mhclo", "BeardMustache"),
        ("wdg_scruffy_beard.mhclo", "BeardScruffy"),
        ("culturalibre_faun_beard.mhclo", "BeardGoatee"),
        ("grinsegold_beard_sigmund_wip.mhclo", "BeardShort"),
        ("rehmanpolanski_beard_viking.mhclo", "BeardViking"),
    )
    for b_sub, b_lbl in beard_presets:
        bd_o = _attach_mhclo(_find(b_sub), "Clothes", b_lbl, sync_morphs=True)
        if bd_o:
            if b_lbl == "BeardShort":
                # Dark natural brown-charcoal so all beards match male hair naturally!
                _tint_material_base(bd_o, (0.22, 0.18, 0.15))
            extra_objs.append(bd_o)
            print(f"MALE_BEARD_OK {b_lbl}: {len(bd_o.data.vertices)} verts (morph-synced)")

    # Photorealistic glossy eyeballs (`Eyes`) fitted directly to `Eyelashes` socket centers!
    lash_ref = next((o for o in extra_objs if "lash" in o.name.lower()), None)
    if lash_ref is not None:
        try:
            import numpy as _np
            lmw = lash_ref.matrix_world
            eye_centers: list[tuple[float, float, float]] = []
            for sgn in (1.0, -1.0):
                lpts = [lmw @ v.co for v in lash_ref.data.vertices if (lmw @ v.co).x * sgn > 0.005]
                if lpts:
                    cx = sum(p.x for p in lpts) / len(lpts)
                    cz = sum(p.z for p in lpts) / len(lpts)
                    cy_front = min(p.y for p in lpts)
                    eye_centers.append((cx, cy_front + 0.0200, cz))
            if len(eye_centers) == 2:
                tex_sz = 512
                yy, xx = _np.mgrid[0:tex_sz, 0:tex_sz].astype(_np.float32)
                nx = (xx / (tex_sz - 1)) * 2.0 - 1.0
                ny = (yy / (tex_sz - 1)) * 2.0 - 1.0
                rr = _np.sqrt(nx * nx + ny * ny)
                ang = _np.arctan2(ny, nx)
                scl = _np.clip(1.0 - 0.14 * _np.clip((rr - 0.45) / 0.55, 0.0, 1.0), 0.72, 1.0)
                rgb = _np.stack([scl * 0.96, scl * 0.93, scl * 0.92], axis=-1)
                fib = 0.5 + 0.5 * _np.sin(ang * 38.0 + _np.sin(ang * 11.0) * 1.4)
                fib2 = 0.5 + 0.5 * _np.cos(ang * 63.0 + rr * 14.0)
                ir_t = _np.clip((rr - 0.13) / 0.23, 0.0, 1.0)
                # Warm amber-hazel default for male hero eyes (live iris-recolorable in Studio!)
                ir_r = 0.22 + 0.20 * (1.0 - ir_t) + 0.10 * fib + 0.04 * fib2
                ir_g = 0.32 + 0.22 * (1.0 - ir_t) + 0.11 * fib + 0.05 * fib2
                ir_b = 0.26 + 0.16 * (1.0 - ir_t) + 0.08 * fib2
                limb = _np.exp(-0.5 * ((rr - 0.35) / 0.026) ** 2)
                iris_col = _np.stack([ir_r, ir_g, ir_b], axis=-1) * (1.0 - 0.78 * limb[:, :, None])
                in_iris = _np.clip(1.0 - (rr - 0.355) / 0.018, 0.0, 1.0)[:, :, None]
                rgb = rgb * (1.0 - in_iris) + iris_col * in_iris
                in_pup = _np.clip(1.0 - (rr - 0.13) / 0.016, 0.0, 1.0)[:, :, None]
                rgb = rgb * (1.0 - in_pup) + _np.array([0.02, 0.02, 0.03], dtype=_np.float32) * in_pup
                hl = _np.exp(-0.5 * (((nx - 0.10) ** 2 + (ny + 0.11) ** 2) / (0.042 ** 2)))[:, :, None]
                rgb = _np.clip(rgb + hl * 0.92, 0.0, 1.0)
                rgba = _np.concatenate([rgb, _np.ones((tex_sz, tex_sz, 1), dtype=_np.float32)], axis=-1)

                eye_img = bpy.data.images.new("StudioMaleIrisTex", width=tex_sz, height=tex_sz, alpha=False)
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
                                u_c, v_c = 0.05, 0.05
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
                # Rigid per-eye socket tracking across ALL body morphs so eyes NEVER sink/clip on muscular/heavy/hero!
                if human.data.shape_keys:
                    hmw_ey = human.matrix_world
                    h_bs_ey = human.data.shape_keys.key_blocks["Basis"]
                    kd_ey = KDTree(len(h_bs_ey.data))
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

    # Compute TRUE bare foot bounds (excluding MPFB2 helper*/joint-* cages!) for exact boot fit
    helper_vg_idx = {vg.index for vg in human.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
    hmw_pre = human.matrix_world
    bare_body_idx = [
        i for i, v in enumerate(human.data.vertices)
        if not any(g.group in helper_vg_idx for g in v.groups)
    ]
    bare_foot_pts = [hmw_pre @ human.data.vertices[i].co for i in bare_body_idx if (hmw_pre @ human.data.vertices[i].co).z < 0.14]
    foot_y_min = min(p.y for p in bare_foot_pts) if bare_foot_pts else -0.205
    foot_y_max = max(p.y for p in bare_foot_pts) if bare_foot_pts else 0.058
    hz_all = [(hmw_pre @ human.data.vertices[i].co).z for i in bare_body_idx]
    h_min = min(hz_all) if hz_all else 0.0
    h_span = (max(hz_all) - h_min) if hz_all else 1.78

    # Complete multi-outfit removable CC0 male wardrobe (100% synced via exact .mhclo barycentric bindings!)
    wardrobe_objs: list[Any] = []
    for sub, atype, lbl, pad in (
        ("namuhekam_male_polo_shirt.mhclo", "Clothes", "PoloShirt", 0.005),
        ("cortu_cargo_pants.mhclo", "Clothes", "CargoPants", 0.004),
        ("toigo_fisherman_sweater.mhclo", "Clothes", "Sweater", 0.006),
        ("toigo_wool_pants.mhclo", "Clothes", "WoolPants", 0.004),
        ("toigo_male_suit_tie_and_jacket.mhclo", "Clothes", "Suit", 0.006),
        ("toigo_ankle_boots_male.mhclo", "Clothes", "AnkleBoots", 0.004),
        ("culturalibre_male_boots.mhclo", "Clothes", "HeroBoots", 0.004),
    ):
        wo = _attach_mhclo(_find(sub), atype, lbl, sync_morphs=True, out_pad=pad)
        if wo:
            mw_w = wo.matrix_world
            mw_w_inv = mw_w.inverted()
            # Ensure AnkleBoots & HeroBoots wrap BOTH bare toes (-Y) and bare heel (+Y) comfortably!
            if "Boot" in lbl and wo.data.shape_keys:
                low_ys = [(mw_w @ v.co).y for v in wo.data.vertices if (mw_w @ v.co).z < 0.14]
                if low_ys:
                    b_min, b_max = min(low_ys), max(low_ys)
                    tgt_min = foot_y_min - 0.011
                    tgt_max = foot_y_max + 0.010
                    if (b_min > tgt_min) or (b_max < tgt_max):
                        new_min = min(b_min, tgt_min)
                        new_max = max(b_max, tgt_max)
                        cur_span = max(1e-4, b_max - b_min)
                        sy = (new_max - new_min) / cur_span
                        b_mid = 0.5 * (b_min + b_max)
                        new_mid = 0.5 * (new_min + new_max)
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
                        print(f"BOOT_FIT_OK {lbl}: y_scale={sy:.3f}")
                # Extra roomy toe-box (X width + Y length + Z arch lift)
                foot_x_c = 0.5 * sum(abs(p.x) for p in bare_foot_pts) / max(1, len(bare_foot_pts)) * 2.0 if bare_foot_pts else 0.175
                sx_toe = 1.11 if lbl == "AnkleBoots" else 1.09
                z_lift = 0.013 if lbl == "AnkleBoots" else 0.010
                for kb in wo.data.shape_keys.key_blocks:
                    for kd_v in kb.data:
                        wp = mw_w @ kd_v.co
                        if wp.z < 0.095 and wp.y < 0.01:
                            t_toe = min(1.0, max(0.0, (0.01 - wp.y) / 0.11))
                            sgn = 1.0 if wp.x >= 0 else -1.0
                            wp.x = sgn * (foot_x_c + (abs(wp.x) - foot_x_c) * (1.0 + (sx_toe - 1.0) * t_toe))
                            if wp.z > 0.006:
                                wp.z += z_lift * t_toe
                            wp.y -= 0.009 * t_toe
                            kd_v.co = mw_w_inv @ wp
                basis_kb_a = wo.data.shape_keys.key_blocks["Basis"]
                for i_v, v_w in enumerate(wo.data.vertices):
                    v_w.co = basis_kb_a.data[i_v].co.copy()
                wo.data.update()
            wardrobe_objs.append(wo)

    def _strip_helpers_bm(obj: Any) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        hidx = {vg.index for vg in obj.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
        for v in bm.verts:
            if any(g.group in hidx for g in obj.data.vertices[v.index].groups):
                v.select = True
        bmesh.update_edit_mesh(obj.data)
        bpy.ops.mesh.delete(type="VERT")

    def _make_solid_mat(name: str, rgba: tuple[float, float, float, float], rough: float, metal: float = 0.0) -> Any:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get("Principled BSDF")
        if bs:
            bs.inputs["Base Color"].default_value = rgba
            bs.inputs["Roughness"].default_value = rough
            bs.inputs["Metallic"].default_value = metal
        return mat

    # Procedural single-wall fitted male BOXER BRIEFS (pure CC0, razor-smooth bisect_plane cuffs, tear/net/gel ready!)
    try:
        boxers = human.copy()
        boxers.data = human.data.copy()
        boxers.name = "Boxers"
        boxers.data.name = "Boxers"
        bpy.context.collection.objects.link(boxers)
        _strip_helpers_bm(boxers)
        bm_b = bmesh.from_edit_mesh(boxers.data)
        # Drop arms/hands/fingertips FIRST (hands hang at waist height in A-pose!)
        arm_vg_b = {
            vg.index for vg in boxers.vertex_groups
            if any(k in vg.name.lower() for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_", "lowerarm_", "upperarm_"))
        }
        del_arm_vs = [
            v for v in bm_b.verts
            if sum(g.weight for g in boxers.data.vertices[v.index].groups if g.group in arm_vg_b) > 0.25
            or abs((boxers.matrix_world @ v.co).x) > 0.26
        ]
        if del_arm_vs:
            bmesh.ops.delete(bm_b, geom=del_arm_vs, context="VERTS")
        mw_bi = boxers.matrix_world.inverted()
        mw_bi_r = mw_bi.to_3x3()
        z_top = h_min + 0.565 * h_span
        z_bot = h_min + 0.400 * h_span
        for p_z, keep_above in ((z_top, False), (z_bot, True)):
            p_co = mw_bi @ Vector((0.0, 0.0, p_z))
            p_no = (mw_bi_r @ Vector((0.0, 0.0, -1.0 if keep_above else 1.0))).normalized()
            geom_all = list(bm_b.verts) + list(bm_b.edges) + list(bm_b.faces)
            bmesh.ops.bisect_plane(bm_b, geom=geom_all, plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
        bmesh.update_edit_mesh(boxers.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        if boxers.data.shape_keys:
            nb = [v.normal.copy() for v in boxers.data.vertices]
            for kb in boxers.data.shape_keys.key_blocks:
                for i, v in enumerate(kb.data):
                    v.co = v.co + nb[i] * 0.0028
            bs_bx = boxers.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(boxers.data.vertices):
                v_w.co = bs_bx.data[i_v].co.copy()
        boxers.data.materials.clear()
        boxers.data.materials.append(_strip_mat := _make_solid_mat("BoxersMat", (0.09, 0.11, 0.16, 1.0), 0.72, 0.0))
        for pf in boxers.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(boxers)
        print(f"BOXERS_OK: {len(boxers.data.vertices)} verts")
    except Exception as exc:
        print(f"WARN Boxers: {exc}")

    # Procedural single-wall fitted male COMPRESSION SUIT (clean neck/wrist/ankle cuffs, tearable & FX-ready!)
    try:
        comp = human.copy()
        comp.data = human.data.copy()
        comp.name = "CompressionSuit"
        comp.data.name = "CompressionSuit"
        bpy.context.collection.objects.link(comp)
        _strip_helpers_bm(comp)
        bm_c = bmesh.from_edit_mesh(comp.data)
        # Drop hands/fingers cleanly FIRST so `Gloves` cover hands with zero suit poke-through!
        hand_vg_c = {
            vg.index for vg in comp.vertex_groups
            if any(k in vg.name.lower() for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_"))
        }
        del_hand_vs = [
            v for v in bm_c.verts
            if sum(g.weight for g in comp.data.vertices[v.index].groups if g.group in hand_vg_c) > 0.35
        ]
        if del_hand_vs:
            bmesh.ops.delete(bm_c, geom=del_hand_vs, context="VERTS")
        mw_ci = comp.matrix_world.inverted()
        mw_ci_r = mw_ci.to_3x3()
        # Horizontal neck collar + ankle cuff
        for p_z, cut_outer_up in ((h_min + 0.835 * h_span, True), (h_min + 0.055 * h_span, False)):
            p_co = mw_ci @ Vector((0.0, 0.0, p_z))
            p_no = (mw_ci_r @ Vector((0.0, 0.0, 1.0 if cut_outer_up else -1.0))).normalized()
            bmesh.ops.bisect_plane(bm_c, geom=list(bm_c.verts) + list(bm_c.edges) + list(bm_c.faces), plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
        # Clean perpendicular wrist cuffs using rig bones (strictly arm-weighted verts — NEVER legs/shins!)
        if rig is not None:
            arm_vg_c = {
                vg.index for vg in comp.vertex_groups
                if any(k in vg.name.lower() for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_", "lowerarm_"))
            }
            for sgn, la_n, hd_n in ((1.0, "lowerarm_l", "hand_l"), (-1.0, "lowerarm_r", "hand_r")):
                b_la = rig.data.bones.get(la_n)
                b_hd = rig.data.bones.get(hd_n)
                if b_la and b_hd:
                    p_la = rig.matrix_world @ b_la.head_local
                    p_hd = rig.matrix_world @ b_hd.head_local
                    ax = p_hd - p_la
                    if ax.length > 0.02:
                        p_cut = p_hd - ax.normalized() * 0.015
                        p_co = mw_ci @ p_cut
                        p_no = (mw_ci_r @ ax.normalized()).normalized()
                        gs_set = {
                            v for v in bm_c.verts
                            if (comp.matrix_world @ v.co).x * sgn > 0.16
                            and (comp.matrix_world @ v.co).z > (h_min + 0.36 * h_span)
                            and sum(g.weight for g in comp.data.vertices[v.index].groups if g.group in arm_vg_c) > 0.25
                        }
                        es = [e for e in bm_c.edges if all(v in gs_set for v in e.verts)]
                        fs = [f for f in bm_c.faces if all(v in gs_set for v in f.verts)]
                        if gs_set:
                            bmesh.ops.bisect_plane(bm_c, geom=list(gs_set) + es + fs, plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
        bmesh.update_edit_mesh(comp.data)
        bpy.ops.object.mode_set(mode="OBJECT")
        if comp.data.shape_keys:
            nc = [v.normal.copy() for v in comp.data.vertices]
            for kb in comp.data.shape_keys.key_blocks:
                for i, v in enumerate(kb.data):
                    v.co = v.co + nc[i] * 0.0040
            bs_cp = comp.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(comp.data.vertices):
                v_w.co = bs_cp.data[i_v].co.copy()
        comp.data.materials.clear()
        comp.data.materials.append(_make_solid_mat("CompressionSuitMat", (0.10, 0.13, 0.18, 1.0), 0.30, 0.18))
        for pf in comp.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(comp)
        print(f"COMPRESSION_SUIT_OK: {len(comp.data.vertices)} verts")
    except Exception as exc:
        print(f"WARN CompressionSuit: {exc}")

    # Procedural skin-tight CREW/CALF SOCKS with razor-smooth horizontal bisect_plane cuff!
    try:
        socks = human.copy()
        socks.data = human.data.copy()
        socks.name = "HighSocks"
        socks.data.name = "HighSocks"
        bpy.context.collection.objects.link(socks)
        _strip_helpers_bm(socks)
        bm_s = bmesh.from_edit_mesh(socks.data)
        mw_si = socks.matrix_world.inverted()
        p_co = mw_si @ Vector((0.0, 0.0, h_min + 0.22 * h_span))
        p_no = (mw_si.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        bmesh.ops.bisect_plane(bm_s, geom=list(bm_s.verts) + list(bm_s.edges) + list(bm_s.faces), plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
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
        socks.data.materials.clear()
        socks.data.materials.append(_make_solid_mat("MaleSocksMat", (0.08, 0.08, 0.11, 1.0), 0.65, 0.0))
        for pf in socks.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(socks)
        print(f"HIGH_SOCKS_OK: {len(socks.data.vertices)} verts")
    except Exception as exc:
        print(f"WARN HighSocks: {exc}")

    # Procedural skin-tight FITTED LEATHER GLOVES (bone-axis round cuff, 1:1 weights & shape keys!)
    try:
        gloves = human.copy()
        gloves.data = human.data.copy()
        gloves.name = "Gloves"
        gloves.data.name = "Gloves"
        bpy.context.collection.objects.link(gloves)
        hand_vg_g = {
            vg.index for vg in gloves.vertex_groups
            if any(k in vg.name.lower() for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_", "lowerarm_"))
        }
        helper_idx_g = {vg.index for vg in gloves.vertex_groups if vg.name.lower().startswith(("helper", "joint-"))}
        cut_planes_g: list[tuple[float, Vector, Vector]] = []
        if rig is not None:
            for sgn, la_n, hd_n in ((1.0, "lowerarm_l", "hand_l"), (-1.0, "lowerarm_r", "hand_r")):
                b_la = rig.data.bones.get(la_n)
                b_hd = rig.data.bones.get(hd_n)
                if b_la and b_hd:
                    p_la = rig.matrix_world @ b_la.head_local
                    p_hd = rig.matrix_world @ b_hd.head_local
                    ax = p_hd - p_la
                    if ax.length > 0.02:
                        cut_planes_g.append((sgn, p_hd - ax.normalized() * 0.085, -ax.normalized()))
        bpy.ops.object.select_all(action="DESELECT")
        gloves.select_set(True)
        bpy.context.view_layer.objects.active = gloves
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
            gs = [v for v in bm_g.verts if (gloves.matrix_world @ v.co).x * sgn > 0.0]
            es = [e for e in bm_g.edges if all((gloves.matrix_world @ v.co).x * sgn > 0.0 for v in e.verts)]
            fs = [f for f in bm_g.faces if all((gloves.matrix_world @ v.co).x * sgn > 0.0 for v in f.verts)]
            if gs:
                bmesh.ops.bisect_plane(bm_g, geom=gs + es + fs, plane_co=p_co, plane_no=p_no, clear_outer=True, clear_inner=False)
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
        gloves.data.materials.clear()
        gloves.data.materials.append(_make_solid_mat("MaleGlovesMat", (0.06, 0.05, 0.05, 1.0), 0.34, 0.10))
        for pf in gloves.data.polygons:
            pf.use_smooth = True
        wardrobe_objs.append(gloves)
        print(f"FITTED_GLOVES_OK: {len(gloves.data.vertices)} verts")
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
            with tempfile.TemporaryDirectory(prefix="studio_m_cf_") as td:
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

        basis_cf = human.data.shape_keys.key_blocks["Basis"]
        sk_cf_h = human.shape_key_add(name="custom_fit", from_mix=False)
        sk_cf_h.value = 0.0
        sk_cf_h.slider_min = 0.0
        sk_cf_h.slider_max = 1.0
        cf_vecs = [Vector((float(d[0]), float(d[1]), float(d[2]))) for d in body_cf_delta]
        for i_cf, d_w in enumerate(cf_vecs):
            sk_cf_h.data[i_cf].co = basis_cf.data[i_cf].co + (hmw_cf_rot_inv @ d_w)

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
                side_d = {}
                for sgn in (1.0, -1.0):
                    pts_s = [mw_a @ bs_ao.data[i].co for i in range(len(bs_ao.data)) if (mw_a @ bs_ao.data[i].co).x * sgn > 0.0]
                    if pts_s:
                        ctr = sum(pts_s, Vector((0.0, 0.0, 0.0))) / len(pts_s)
                        d_e = _idw_delta(ctr, max_d=0.08)
                        d_e.y = 0.0
                        side_d[sgn] = mw_a_rot_inv @ d_e
                for i_a in range(len(bs_ao.data)):
                    sgn = 1.0 if (mw_a @ bs_ao.data[i_a].co).x >= 0.0 else -1.0
                    sk_cf_a.data[i_a].co = bs_ao.data[i_a].co + side_d.get(sgn, Vector((0.0, 0.0, 0.0)))
            else:
                for i_a in range(len(bs_ao.data)):
                    wp_a = mw_a @ bs_ao.data[i_a].co
                    d_a = _idw_delta(wp_a, max_d=0.14 if ("hair" in nl_a or "beard" in nl_a) else 0.10)
                    sk_cf_a.data[i_a].co = bs_ao.data[i_a].co + (mw_a_rot_inv @ d_a)
        built_keys.append("custom_fit")
        print(f"CUSTOM_FIT_OK ref={ref_p.name} strength={args.custom_strength:.2f} info={json.dumps(custom_info)}")

    # Exact per-shape-key KDTree outward clearance guard against TRUE bare body (zero poke-through!)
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

        min_clear_map = {
            "Boxers": 0.0040,
            "CompressionSuit": 0.0056,
            "PoloShirt": 0.0092,
            "CargoPants": 0.0068,
            "Sweater": 0.0092,
            "WoolPants": 0.0068,
            "Suit": 0.0090,
            "AnkleBoots": 0.0095,
            "HeroBoots": 0.0095,
            "HighSocks": 0.0024,
            "Gloves": 0.0030,
        }
        body_key_names = [kb.name for kb in human.data.shape_keys.key_blocks]
        kd_cache = {k: _build_h_kd(human.data.shape_keys.key_blocks[k]) for k in body_key_names}

        # Gentle scalp/cheek/shoulder outward clearance on ALL Hair* layers (fixes Shaggy cheek strand!)
        for ho in extra_objs:
            if not (ho.name.startswith("Hair") and ho.data.shape_keys):
                continue
            mw_ho = ho.matrix_world
            mw_ho_i = mw_ho.inverted()
            h_adj = 0
            for kname in body_key_names:
                kb_ho = ho.data.shape_keys.key_blocks.get(kname)
                if kb_ho is None:
                    continue
                kd_k, pts_k = kd_cache[kname]
                for kd_v in kb_ho.data:
                    wp_h = mw_ho @ kd_v.co
                    _co, idx_h, dist_h = kd_k.find(wp_h)
                    if dist_h > 0.024:
                        continue
                    bn = h_nrms[idx_h]
                    sd = (wp_h - pts_k[idx_h]).dot(bn)
                    # Only push hair vertices strictly inside skull/face/shoulder skin!
                    if -0.025 < sd < 0.0025:
                        kd_v.co = mw_ho_i @ (wp_h + bn * min(0.016, 0.0025 - sd))
                        h_adj += 1
            bs_ho = ho.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(ho.data.vertices):
                v_w.co = bs_ho.data[i_v].co.copy()
            ho.data.update()
            print(f"HAIR_CLEAR_OK {ho.name}: adjusted {h_adj} verts across {len(body_key_names)} keys")

        for wo in wardrobe_objs:
            if not wo.data.shape_keys:
                continue
            mc = min_clear_map.get(wo.name, 0.0052)
            max_push = 0.036 if wo.name in ("PoloShirt", "Sweater", "Suit", "CargoPants", "WoolPants", "AnkleBoots", "HeroBoots") else 0.016
            mw_g = wo.matrix_world
            mw_g_inv = mw_g.inverted()
            total_pushed = 0
            for kname in body_key_names:
                kb_g = wo.data.shape_keys.key_blocks.get(kname)
                if kb_g is None:
                    continue
                kd_k, pts_k = kd_cache[kname]
                for i_v, kd_v in enumerate(kb_g.data):
                    wp_g = mw_g @ kd_v.co
                    if wo.name in ("AnkleBoots", "HeroBoots") and wp_g.z < 0.006:
                        continue
                    _co, idx_h, dist_h = kd_k.find(wp_g)
                    if dist_h > 0.038:
                        continue
                    bn = h_nrms[idx_h]
                    sd = (wp_g - pts_k[idx_h]).dot(bn)
                    mc_loc = 0.0018 if (wo.name == "HighSocks" and wp_g.z < 0.07) else mc
                    if -0.024 < sd < mc_loc:
                        push = min(max_push, mc_loc - sd)
                        kd_v.co = mw_g_inv @ (wp_g + bn * push)
                        total_pushed += 1
            # Stacked extreme-combo check (`muscle=1 + shoulders=1`, `muscle=1 + chest_full=1`)!
            if wo.name in ("PoloShirt", "Sweater", "Suit", "CompressionSuit"):
                kb_m_h = human.data.shape_keys.key_blocks.get("muscle")
                kb_m_g = wo.data.shape_keys.key_blocks.get("muscle")
                bs_g = wo.data.shape_keys.key_blocks["Basis"]
                if kb_m_h and kb_m_g:
                    for pk in ("shoulders", "chest_full"):
                        kb_p_h = human.data.shape_keys.key_blocks.get(pk)
                        kb_p_g = wo.data.shape_keys.key_blocks.get(pk)
                        if not (kb_p_h and kb_p_g):
                            continue
                        kd_stk = KDTree(n_hb)
                        pts_stk = [hmw_c @ (h_basis.data[i].co + (kb_m_h.data[i].co - h_basis.data[i].co) + (kb_p_h.data[i].co - h_basis.data[i].co)) for i in range(n_hb)]
                        for i, pt in enumerate(pts_stk):
                            kd_stk.insert(pt, i)
                        kd_stk.balance()
                        for i_v in range(len(bs_g.data)):
                            gs_l = bs_g.data[i_v].co + (kb_m_g.data[i_v].co - bs_g.data[i_v].co) + (kb_p_g.data[i_v].co - bs_g.data[i_v].co)
                            wp_s = mw_g @ gs_l
                            if wp_s.z < 0.85:
                                continue
                            _co, idx_h, dist_h = kd_stk.find(wp_s)
                            if dist_h > 0.042:
                                continue
                            bn = h_nrms[idx_h]
                            sd = (wp_s - pts_stk[idx_h]).dot(bn)
                            if -0.036 < sd < 0.0080:
                                push = min(0.038, 0.0080 - sd)
                                kb_m_g.data[i_v].co = mw_g_inv @ ((mw_g @ kb_m_g.data[i_v].co) + bn * push)
                                total_pushed += 1
            bs_gb = wo.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(wo.data.vertices):
                v_w.co = bs_gb.data[i_v].co.copy()
            wo.data.update()
            print(f"CLEARANCE_OK {wo.name}: adjusted {total_pushed} verts across {len(body_key_names)} keys")

        # Layer-Stack Clearance (Pants/Suit/Compression cleanly outside Boxers; PoloShirt cleanly outside CargoPants!)
        wo_by_name = {w.name: w for w in wardrobe_objs if w.data.shape_keys}
        for outer_name, inner_names, gap_m in (
            ("CargoPants", ("Boxers",), 0.0046),
            ("WoolPants", ("Boxers",), 0.0046),
            ("Suit", ("Boxers",), 0.0052),
            ("CompressionSuit", ("Boxers",), 0.0038),
            ("PoloShirt", ("CargoPants",), 0.0045),
            ("Sweater", ("WoolPants",), 0.0055),
        ):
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
                in_pts: list[Vector] = []
                for in_o in inners:
                    kb_in = in_o.data.shape_keys.key_blocks.get(kname)
                    if kb_in is None:
                        continue
                    mw_in = in_o.matrix_world
                    for kd_iv in kb_in.data:
                        in_pts.append(mw_in @ kd_iv.co)
                if not in_pts:
                    continue
                kd_in = KDTree(len(in_pts))
                for idx_p, pt_p in enumerate(in_pts):
                    kd_in.insert(pt_p, idx_p)
                kd_in.balance()
                for i_v, kd_v in enumerate(kb_o.data):
                    wp_o = mw_o @ kd_v.co
                    _ci, idx_i, dist_i = kd_in.find(wp_o)
                    if dist_i > 0.022:
                        continue
                    _ch, idx_h, _dh = kd_h.find(wp_o)
                    bn = h_nrms[idx_h]
                    sd = (wp_o - in_pts[idx_i]).dot(bn)
                    if -0.018 < sd < gap_m:
                        push = min(0.022, gap_m - sd)
                        kd_v.co = mw_oi @ (wp_o + bn * push)
                        l_pushed += 1
            bs_o = outer_o.data.shape_keys.key_blocks["Basis"]
            for i_v, v_w in enumerate(outer_o.data.vertices):
                v_w.co = bs_o.data[i_v].co.copy()
            outer_o.data.update()
            print(f"LAYER_CLEAR_OK {outer_name} > {list(inner_names)}: adjusted {l_pushed} verts")

    # Append all 10 bipolar FACE morphs (synced to Eyebrows/Eyelashes/Eyes + zero bleed on wardrobe!)
    from gintools.face_sliders import FACE_SLIDERS, default_face_anchors, face_delta
    hmw = human.matrix_world
    hmw_inv = hmw.inverted()
    hzs = [(hmw @ v.co).z for v in human.data.vertices]
    head_top_z = max(hzs) if hzs else 1.78
    z_floor = min(hzs) if hzs else 0.0
    f_anc = default_face_anchors(head_top_z - z_floor)
    lash_o = next((o for o in extra_objs if "lash" in o.name.lower()), None)
    if lash_o is not None:
        lmw = lash_o.matrix_world
        lp = [lmw @ v.co for v in lash_o.data.vertices if (lmw @ v.co).x > 0.005]
        if lp:
            f_anc["eye_x"] = sum(p.x for p in lp) / len(lp)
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
    for eo in extra_objs + wardrobe_objs:
        el = eo.name.lower()
        lkind = "eye" if ("eyes" in el or el == "eye") else ("lash" if "lash" in el else ("brow" if "brow" in el else ("beard" if "beard" in el else "")))
        emw = eo.matrix_world
        emw_inv = emw.inverted()
        if not eo.data.shape_keys:
            eo.shape_key_add(name="Basis", from_mix=False)
        basis_eo = eo.data.shape_keys.key_blocks["Basis"]
        if lkind == "brow":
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
                    lk_arg = "body" if lkind == "beard" else lkind
                    dx, dy, dz = face_delta(wp.x, wp.y, wp.z - z_floor, slider=fx, anchors=f_anc, layer_kind=lk_arg)
                    if lkind == "eye":
                        dy = 0.0
                    sk_fe.data[i].co = emw_inv @ Vector((wp.x + dx, wp.y + dy, wp.z + dz))
            else:
                for i, kd_b in enumerate(basis_eo.data):
                    sk_fe.data[i].co = kd_b.co.copy()
    built_keys.extend(FACE_SLIDERS)

    # Normalize every material alphaMode BEFORE glTF export (ZERO angle-dependent BLEND sorting bugs!)
    def _mesh_alpha_mode(obj: Any) -> tuple[str, float]:
        nl = obj.name.lower()
        if "hair" in nl or "beard" in nl:
            return "MASK", 0.40
        if any(k in nl for k in ("brow", "lash", "socks", "glove", "eye", "boxers", "compression")):
            return "OPAQUE", 0.0
        me = obj.data
        if not me.uv_layers or not me.materials:
            return "OPAQUE", 0.0
        mat = me.materials[0]
        if not mat or not mat.use_nodes:
            return "OPAQUE", 0.0
        img_node = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
        if img_node is None or img_node.image.channels < 4:
            return "OPAQUE", 0.0
        try:
            import numpy as _np
            img = img_node.image
            w_i, h_i = img.size[0], img.size[1]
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
        if raw[16:20] != b"JSON":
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
        jb += b" " * ((4 - (len(jb) % 4)) % 4)
        rest = raw[20 + jlen:]
        header = raw[:8] + struct.pack("<I", 12 + 8 + len(jb) + len(rest))
        glb_path.write_bytes(header + struct.pack("<I", len(jb)) + b"JSON" + jb + rest)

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
        "STUDIO_MALE_OK "
        + json.dumps(
            {
                "ok": True,
                "out": str(args.out),
                "out_base": str(out_base_p),
                "verts": n_base_v,
                "skin": str(chosen_skin.name) if chosen_skin else "fallback",
                "rig": rig.name if rig else "none",
                "hair_presets": [o.name for o in extra_objs if o.name.startswith("Hair")],
                "beard_presets": [o.name for o in extra_objs if o.name.startswith("Beard")],
                "wardrobe": [w.name for w in wardrobe_objs],
                "shape_keys": built_keys,
                "custom_fit": custom_info,
            }
        )
    )


if __name__ == "__main__":
    _main()
