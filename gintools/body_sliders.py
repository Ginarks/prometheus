"""Parametric Body Triangle & Per-Part Morph Slider Engine (`gintools/body_sliders.py`).

Unifies rigid body presets into a continuous, modular **Character DNA** space supporting
**both female AND male** builds:
  1. **Body Triangle** (`slim`, `muscular`, `heavy` — auto-normalized barycentric weights summing to 1.0):
     Blend seamlessly between lean/slim, athletic/muscular, and heavy/broad silhouettes!
  2. **14 Granular Per-Part Sliders** (`-1.0 .. +1.0` each):
     `waist`, `hips`, `bust`, `chest`, `glutes`, `thighs`, `calves`, `shoulders`, `arms`,
     `belly`, `height`, `legs`, `neck`, `head_scale`.
  3. **Named Presets** (`default`, `heroic`, `stylized`, `curvy`, `hourglass`, `slim`, `muscular`,
     `heavy`, `athletic`, `brute`) are simply coordinates inside this slider space — so you can
     start from any preset and slide smoothly toward any other preset or fine-tune a single part!
  4. **DNA Persistence & Recalibration**: save `<character>.dna.json` alongside every build and
     re-run later with `dna=<path>` + any overridden slider!

Zero Blender imports — runs anywhere (CLI, Prometheus, web editor, unit tests) in <1ms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Every named preset expressed as `(triangle_weights, per_part_sliders)`.
PRESET_COORDS: dict[str, dict[str, Any]] = {
    "default": {
        "triangle": {"slim": 0.5, "muscular": 0.25, "heavy": 0.25},
        "sliders": {},
    },
    "slim": {
        "triangle": {"slim": 1.0, "muscular": 0.0, "heavy": 0.0},
        "sliders": {"waist": -0.25, "thighs": -0.20, "arms": -0.20, "belly": -0.45},
    },
    "muscular": {
        "triangle": {"slim": 0.0, "muscular": 1.0, "heavy": 0.0},
        "sliders": {"shoulders": 0.65, "chest": 0.65, "arms": 0.65, "waist": -0.35, "thighs": 0.50, "calves": 0.45, "belly": -0.60},
    },
    "heavy": {
        "triangle": {"slim": 0.0, "muscular": 0.0, "heavy": 1.0},
        "sliders": {"belly": 0.72, "waist": 0.65, "hips": 0.58, "thighs": 0.62, "calves": 0.42, "arms": 0.48, "chest": 0.45, "neck": 0.35},
    },
    "athletic": {
        "triangle": {"slim": 0.30, "muscular": 0.65, "heavy": 0.05},
        "sliders": {"shoulders": 0.40, "waist": -0.42, "hips": 0.22, "thighs": 0.32, "calves": 0.28, "belly": -0.55},
    },
    "heroic": {
        "triangle": {"slim": 0.22, "muscular": 0.62, "heavy": 0.16},
        "sliders": {"height": 0.38, "legs": 0.36, "shoulders": 0.32, "waist": -0.38, "hips": 0.24, "thighs": 0.20, "head_scale": -0.28},
    },
    "stylized": {
        "triangle": {"slim": 0.35, "muscular": 0.45, "heavy": 0.20},
        "sliders": {"height": 0.48, "legs": 0.48, "shoulders": 0.28, "waist": -0.48, "hips": 0.34, "head_scale": -0.38},
    },
    "curvy": {
        "triangle": {"slim": 0.15, "muscular": 0.35, "heavy": 0.50},
        "sliders": {"height": 0.35, "legs": 0.34, "waist": -0.74, "hips": 0.72, "bust": 0.64, "glutes": 0.64, "thighs": 0.48, "belly": -0.45, "head_scale": -0.25},
    },
    "hourglass": {
        "triangle": {"slim": 0.12, "muscular": 0.38, "heavy": 0.50},
        "sliders": {"height": 0.38, "legs": 0.38, "waist": -0.82, "hips": 0.78, "bust": 0.72, "glutes": 0.72, "thighs": 0.52, "belly": -0.50, "head_scale": -0.25},
    },
    "brute": {
        "triangle": {"slim": 0.0, "muscular": 0.68, "heavy": 0.32},
        "sliders": {"height": 0.55, "shoulders": 0.85, "chest": 0.82, "arms": 0.80, "thighs": 0.68, "calves": 0.62, "neck": 0.58, "waist": 0.22},
    },
}

VALID_SLIDERS: tuple[str, ...] = (
    "waist", "hips", "bust", "chest", "glutes", "thighs", "calves",
    "shoulders", "arms", "belly", "height", "legs", "neck", "head_scale",
)


def normalize_triangle(tri: dict[str, float] | None) -> dict[str, float]:
    """Normalize `(slim, muscular, heavy)` barycentric triangle weights to sum cleanly to 1.0."""
    raw = {"slim": 0.5, "muscular": 0.25, "heavy": 0.25}
    if tri:
        raw = {
            "slim": max(0.0, float(tri.get("slim", 0.0))),
            "muscular": max(0.0, float(tri.get("muscular", 0.0))),
            "heavy": max(0.0, float(tri.get("heavy", 0.0))),
        }
    tot = raw["slim"] + raw["muscular"] + raw["heavy"]
    if tot <= 1e-6:
        return {"slim": 0.5, "muscular": 0.25, "heavy": 0.25}
    return {k: round(v / tot, 4) for k, v in raw.items()}


def parse_kv_floats(spec: str) -> dict[str, float]:
    """Parse `k=v,k2=v2` or `k:v,k2:v2` into a float dictionary."""
    out: dict[str, float] = {}
    for tok in (spec or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        sep = "=" if "=" in tok else (":" if ":" in tok else "")
        if not sep:
            continue
        k, v = tok.split(sep, 1)
        out[k.strip().lower()] = float(v.strip())
    return out


def _add_signed_target(targets: dict[str, float], incr_key: str, decr_key: str, val: float) -> None:
    v = max(-1.0, min(1.0, float(val)))
    if v > 1e-3:
        targets[incr_key] = max(targets.get(incr_key, 0.0), v)
    elif v < -1e-3:
        targets[decr_key] = max(targets.get(decr_key, 0.0), -v)


def resolve_body_morph(
    *,
    base_preset: str = "default",
    gender: str = "female",
    triangle: dict[str, float] | None = None,
    sliders: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Compile `(base_preset, gender, triangle, sliders)` into MPFB2 `(phenotype, targets, dna)`."""
    p_cfg = PRESET_COORDS.get((base_preset or "default").lower(), PRESET_COORDS["default"])
    tri = normalize_triangle(triangle if triangle is not None else p_cfg["triangle"])
    merged_sl: dict[str, float] = dict(p_cfg.get("sliders", {}))
    if sliders:
        for k, v in sliders.items():
            kl = k.strip().lower()
            if kl in VALID_SLIDERS:
                merged_sl[kl] = max(-1.0, min(1.0, float(v)))

    is_male = (gender or "female").strip().lower().startswith("m")
    # Continuous barycentric phenotype mapping across the Slim / Muscular / Heavy triangle!
    slim, musc, heavy = tri["slim"], tri["muscular"], tri["heavy"]
    weight = 0.22 * slim + 0.50 * musc + 0.94 * heavy
    muscle = 0.22 * slim + 0.92 * musc + 0.34 * heavy
    height = 0.52 + 0.26 * merged_sl.get("height", 0.0)
    props = 0.62 + 0.28 * max(0.0, merged_sl.get("legs", 0.0)) + 0.16 * musc

    phenotype: dict[str, float] = {
        "weight": round(max(0.0, min(1.0, weight)), 4),
        "muscle": round(max(0.0, min(1.0, muscle)), 4),
        "height": round(max(0.0, min(1.0, height)), 4),
        "proportions": round(max(0.0, min(1.0, props)), 4),
    }
    if not is_male:
        bust_v = merged_sl.get("bust", 0.0)
        phenotype["cupsize"] = round(max(0.0, min(1.0, 0.48 + 0.38 * bust_v + 0.18 * heavy)), 4)
        phenotype["firmness"] = round(max(0.0, min(1.0, 0.68 + 0.20 * musc - 0.16 * heavy)), 4)

    # Granular verified MPFB2 `.target.gz` morphs
    targets: dict[str, float] = {}
    _add_signed_target(targets, "torso/measure-waist-circ-incr", "torso/measure-waist-circ-decr", merged_sl.get("waist", 0.0))
    _add_signed_target(targets, "torso/measure-hips-circ-incr", "torso/measure-hips-circ-decr", merged_sl.get("hips", 0.0))
    _add_signed_target(targets, "buttocks/buttocks-volume-incr", "buttocks/buttocks-volume-decr", merged_sl.get("glutes", 0.0))
    _add_signed_target(targets, "legs/measure-thigh-circ-incr", "legs/measure-thigh-circ-decr", merged_sl.get("thighs", 0.0))
    _add_signed_target(targets, "legs/measure-calf-circ-incr", "legs/measure-calf-circ-decr", merged_sl.get("calves", 0.0))
    _add_signed_target(targets, "torso/measure-shoulder-dist-incr", "torso/measure-shoulder-dist-decr", merged_sl.get("shoulders", 0.0))
    _add_signed_target(targets, "torso/measure-frontchest-dist-incr", "torso/measure-frontchest-dist-decr", merged_sl.get("chest", 0.0))
    _add_signed_target(targets, "neck/measure-neck-circ-incr", "neck/measure-neck-circ-decr", merged_sl.get("neck", 0.0))

    if is_male:
        ch = merged_sl.get("chest", 0.0)
        _add_signed_target(targets, "torso/torso-muscle-pectoral-incr", "torso/torso-muscle-pectoral-decr", ch)
    else:
        bu = merged_sl.get("bust", 0.0)
        _add_signed_target(targets, "breast/breast-volume-vert-up", "breast/breast-volume-vert-down", bu * 0.65)
        if bu > 0.05:
            targets["breast/breast-point-incr"] = round(bu * 0.34, 3)

    arms = merged_sl.get("arms", 0.0)
    if abs(arms) > 0.02:
        for side in ("l", "r"):
            _add_signed_target(targets, f"arms/{side}-upperarm-muscle-incr", f"arms/{side}-upperarm-muscle-decr", arms * (0.75 + 0.25 * musc))
            if heavy > 0.35 and arms > 0:
                targets[f"arms/{side}-upperarm-fat-incr"] = round(arms * heavy * 0.65, 3)

    belly = merged_sl.get("belly", 0.0)
    if belly > 0.02:
        targets["stomach/stomach-tone-decr"] = round(min(1.0, belly * 0.85), 3)
        targets["stomach/stomach-navel-out"] = round(min(1.0, belly * 0.55), 3)
    elif belly < -0.02:
        targets["stomach/stomach-tone-incr"] = round(min(1.0, -belly * 0.85), 3)

    legs = merged_sl.get("legs", 0.0)
    _add_signed_target(targets, "legs/measure-upperleg-height-incr", "legs/measure-upperleg-height-decr", legs)
    _add_signed_target(targets, "legs/measure-lowerleg-height-incr", "legs/measure-lowerleg-height-decr", legs * 0.88)

    hs = merged_sl.get("head_scale", 0.0)
    if abs(hs) > 0.02:
        _add_signed_target(targets, "head/head-scale-vert-incr", "head/head-scale-vert-decr", hs * 0.45)
        _add_signed_target(targets, "head/head-scale-horiz-incr", "head/head-scale-horiz-decr", hs * 0.38)
        _add_signed_target(targets, "head/head-scale-depth-incr", "head/head-scale-depth-decr", hs * 0.30)

    dna = {
        "schema": "gintools.character_dna.v1",
        "gender": "male" if is_male else "female",
        "base_preset": (base_preset or "default").lower(),
        "triangle": tri,
        "sliders": {k: round(v, 3) for k, v in sorted(merged_sl.items()) if abs(v) > 1e-3},
        "phenotype": phenotype,
    }
    return phenotype, targets, dna


def save_dna(path: str | Path, dna: dict[str, Any]) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dna, indent=2), encoding="utf-8")
    return out_p


def load_dna(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
