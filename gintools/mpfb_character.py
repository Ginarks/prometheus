"""Distinct MPFB2 Character Identity & Living Expression Generator (`gintools/mpfb_character.py`).

Uses the 1,258 locally installed MakeHuman/MPFB2 artist-sculpted anatomical, asymmetry, and
expression targets to break out of the "same generic default face" trap completely!

Run headless via Blender:
    blender --background --python gintools/mpfb_character.py -- --preset elena --out /tmp/elena_base.glb
"""

from __future__ import annotations

import json
from typing import Any

# Curated, unmistakably distinct human/fantasy identities using REAL MPFB2 target names!
# Each mixes bone structure + ethnicity/macro + nose/lip/jaw/eye shape + subtle human asymmetry + real expression.
IDENTITY_PRESETS: dict[str, dict[str, Any]] = {
    "elena": {
        "description": "Warm oval-faced heroine — sculpted cheekbones, soft smile, natural asymmetry",
        "phenotype": {"gender": 0.0, "age": 0.50, "muscle": 0.42, "weight": 0.44, "height": 0.54, "proportions": 0.58},
        "race": {"caucasian": 0.72, "african": 0.14, "asian": 0.14},
        "targets": {
            "head/head-oval": 0.55,
            "head/head-invertedtriangular": 0.25,
            "cheek/l-cheek-bones-incr": 0.52,
            "cheek/r-cheek-bones-incr": 0.52,
            "cheek/l-cheek-volume-incr": 0.18,
            "cheek/r-cheek-volume-incr": 0.18,
            "chin/chin-height-decr": 0.18,
            "chin/chin-width-decr": 0.28,
            "chin/chin-prominent-incr": 0.18,
            "nose/nose-width1-decr": 0.35,
            "nose/nose-width2-decr": 0.30,
            "nose/nose-point-up": 0.16,
            "nose/nose-volume-decr": 0.22,
            "mouth/mouth-cupidsbow-incr": 0.55,
            "mouth/mouth-lowerlip-volume-incr": 0.42,
            "mouth/mouth-upperlip-volume-incr": 0.26,
            "mouth/mouth-dimples-in": 0.32,
            "eyes/l-eye-corner2-up": 0.30,
            "eyes/r-eye-corner2-up": 0.30,
            "eyes/l-eye-scale-incr": 0.22,
            "eyes/r-eye-scale-incr": 0.22,
            "eyebrows/eyebrows-angle-up": 0.22,
            # Subtle organic asymmetry (breaks uncanny CGI mirror-symmetry!)
            "asym/asym-brown-1-l": 0.20,
            "asym/asym-cheek-1-r": 0.16,
            # Real living warm smile expression!
            "expression/mouth-corner-puller": 0.44,
            "expression/mouth-elevation": 0.22,
            "expression/eyebrows-left-extern-up": 0.28,
            "expression/eyebrows-right-inner-up": 0.18,
            "expression/eye-left-slit": 0.12,
            "expression/eye-right-slit": 0.10,
        },
    },
    "sora": {
        "description": "Sharp diamond-faced stylized character — button nose, wide eyes, playful smirk",
        "phenotype": {"gender": 0.0, "age": 0.40, "muscle": 0.36, "weight": 0.38, "height": 0.42, "proportions": 0.62},
        "race": {"caucasian": 0.22, "african": 0.04, "asian": 0.74},
        "targets": {
            "head/head-diamond": 0.55,
            "head/head-round": 0.22,
            "cheek/l-cheek-bones-incr": 0.42,
            "cheek/r-cheek-bones-incr": 0.42,
            "cheek/l-cheek-inner-incr": 0.24,
            "cheek/r-cheek-inner-incr": 0.24,
            "chin/chin-triangle": 0.55,
            "chin/chin-height-decr": 0.32,
            "chin/chin-width-decr": 0.40,
            "nose/nose-point-up": 0.52,
            "nose/nose-scale-depth-decr": 0.28,
            "nose/nose-width1-decr": 0.30,
            "nose/nose-nostrils-width-decr": 0.35,
            "mouth/mouth-scale-horiz-decr": 0.25,
            "mouth/mouth-lowerlip-volume-incr": 0.50,
            "mouth/mouth-upperlip-volume-incr": 0.35,
            "mouth/mouth-cupidsbow-incr": 0.62,
            "eyes/l-eye-scale-incr": 0.58,
            "eyes/r-eye-scale-incr": 0.58,
            "eyes/l-eye-height2-incr": 0.34,
            "eyes/r-eye-height2-incr": 0.34,
            "eyes/l-eye-epicanthus-in": 0.28,
            "eyes/r-eye-epicanthus-in": 0.28,
            "eyes/l-eye-corner2-up": 0.38,
            "eyes/r-eye-corner2-up": 0.38,
            "forehead/forehead-scale-vert-incr": 0.28,
            "asym/asym-brown-2-r": 0.24,
            # Bright playful asymmetric smirk!
            "expression/mouth-corner-puller": 0.52,
            "expression/mouth-upward-retraction": 0.24,
            "expression/eyebrows-left-extern-up": 0.45,
            "expression/eyebrows-right-down": 0.14,
            "expression/eye-left-opened-up": 0.22,
            "expression/eye-right-opened-up": 0.18,
        },
    },
    "sylvae": {
        "description": "Tall noble elf — angular face, aquiline nose, pointed ears, serene hooded gaze",
        "phenotype": {"gender": 0.0, "age": 0.52, "muscle": 0.46, "weight": 0.34, "height": 0.68, "proportions": 0.72},
        "race": {"caucasian": 0.66, "african": 0.16, "asian": 0.18},
        "targets": {
            "head/head-invertedtriangular": 0.68,
            "head/head-scale-vert-incr": 0.30,
            "head/head-scale-horiz-decr": 0.22,
            "cheek/l-cheek-bones-incr": 0.72,
            "cheek/r-cheek-bones-incr": 0.72,
            "cheek/l-cheek-volume-decr": 0.28,
            "cheek/r-cheek-volume-decr": 0.28,
            "chin/chin-triangle": 0.48,
            "chin/chin-width-decr": 0.48,
            "chin/chin-prominent-incr": 0.28,
            "nose/nose-hump-incr": 0.34,
            "nose/nose-scale-vert-incr": 0.24,
            "nose/nose-width1-decr": 0.45,
            "nose/nose-width2-decr": 0.42,
            "nose/nose-nostrils-width-decr": 0.40,
            "ears/l-ear-shape-pointed": 1.00,
            "ears/r-ear-shape-pointed": 1.00,
            "ears/l-ear-scale-incr": 0.58,
            "ears/r-ear-scale-incr": 0.58,
            "ears/l-ear-rot-backward": 0.25,
            "ears/r-ear-rot-backward": 0.25,
            "eyes/l-eye-corner2-up": 0.55,
            "eyes/r-eye-corner2-up": 0.55,
            "eyes/l-eye-height2-decr": 0.22,
            "eyes/r-eye-height2-decr": 0.22,
            "eyes/l-eye-scale-incr": 0.25,
            "eyes/r-eye-scale-incr": 0.25,
            "mouth/mouth-scale-horiz-decr": 0.16,
            "mouth/mouth-upperlip-height-incr": 0.22,
            "mouth/mouth-lowerlip-volume-incr": 0.24,
            "forehead/forehead-temple-decr": 0.22,
            # Serene knowing half-smile & poised brows
            "expression/mouth-corner-puller": 0.26,
            "expression/eyebrows-left-inner-up": 0.20,
            "expression/eyebrows-right-extern-up": 0.32,
            "expression/eye-left-slit": 0.18,
            "expression/eye-right-slit": 0.18,
        },
    },
    "concept_base": {
        "description": "Balanced clean neutral base ready for Hunyuan3D reference face-wrapping",
        "phenotype": {"gender": 0.0, "age": 0.48, "muscle": 0.44, "weight": 0.44, "height": 0.54, "proportions": 0.58},
        "race": {"caucasian": 0.78, "african": 0.10, "asian": 0.12},
        "targets": {
            "head/head-oval": 0.35,
            "cheek/l-cheek-bones-incr": 0.32,
            "cheek/r-cheek-bones-incr": 0.32,
            "nose/nose-width1-decr": 0.24,
            "mouth/mouth-lowerlip-volume-incr": 0.30,
            "mouth/mouth-cupidsbow-incr": 0.38,
            "expression/mouth-corner-puller": 0.24,
            "expression/eyebrows-left-extern-up": 0.16,
        },
    },
}


def _find_target_path(target_root, rel_key: str):
    """Resolve `category/name` to the actual `.target.gz` / `.target` file in MPFB2."""
    parts = rel_key.split("/", 1)
    if len(parts) == 2:
        cat, name = parts
        base = target_root / cat
    else:
        name = rel_key
        base = target_root
    if not base.exists():
        return None
    for pat in (f"{name}.target.gz", f"{name}.target"):
        hits = list(base.rglob(pat))
        if hits:
            return hits[0]
    return None


def _run_in_blender() -> int:
    import argparse
    from pathlib import Path
    import sys

    import bpy
    import bl_ext.blender_org.mpfb as mpfb_mod
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=tuple(IDENTITY_PRESETS.keys()), default="elena")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    cfg = IDENTITY_PRESETS[args.preset]
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    macro = TargetService.get_default_macro_info_dict()
    for k, v in cfg["phenotype"].items():
        if k in macro:
            macro[k] = max(0.0, min(1.0, float(v)))
    if "race" in macro:
        macro["race"] = dict(cfg["race"])
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=False,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    human.name = "base"
    target_root = Path(mpfb_mod.__file__).parent / "data" / "targets"

    applied = []
    missed = []
    for key, val in cfg["targets"].items():
        tp = _find_target_path(target_root, key)
        if tp is None:
            missed.append(key)
            continue
        try:
            TargetService.load_target(human, str(tp), weight=float(val))
            applied.append(key)
        except Exception as e:
            missed.append(f"{key}:{e}")

    TargetService.bake_targets(human)
    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    if "Hide helpers" in human.modifiers:
        bpy.ops.object.modifier_apply(modifier="Hide helpers")
    sub = human.modifiers.new("SmoothQuad", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub.name)
    bpy.ops.object.shade_smooth()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
    )
    print("MPFB_IDENTITY_OK", json.dumps({
        "preset": args.preset,
        "out": str(out_p),
        "verts": len(human.data.vertices),
        "applied_n": len(applied),
        "missed": missed,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
