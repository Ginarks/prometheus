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
        "gender_style": "female",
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
        "description": "Sharp diamond-faced stylized character — button nose, wide eyes, warm smirk",
        "gender_style": "female",
        "phenotype": {"gender": 0.0, "age": 0.42, "muscle": 0.36, "weight": 0.40, "height": 0.44, "proportions": 0.62},
        "race": {"caucasian": 0.24, "african": 0.04, "asian": 0.72},
        "targets": {
            "head/head-diamond": 0.52,
            "head/head-round": 0.22,
            "cheek/l-cheek-bones-incr": 0.40,
            "cheek/r-cheek-bones-incr": 0.40,
            "cheek/l-cheek-inner-incr": 0.22,
            "cheek/r-cheek-inner-incr": 0.22,
            "chin/chin-triangle": 0.48,
            "chin/chin-height-decr": 0.26,
            "chin/chin-width-decr": 0.36,
            "nose/nose-point-up": 0.44,
            "nose/nose-scale-depth-decr": 0.24,
            "nose/nose-width1-decr": 0.30,
            "nose/nose-nostrils-width-decr": 0.32,
            "mouth/mouth-scale-horiz-decr": 0.22,
            "mouth/mouth-lowerlip-volume-incr": 0.46,
            "mouth/mouth-upperlip-volume-incr": 0.32,
            "mouth/mouth-cupidsbow-incr": 0.55,
            "eyes/l-eye-scale-incr": 0.42,
            "eyes/r-eye-scale-incr": 0.42,
            "eyes/l-eye-height2-incr": 0.24,
            "eyes/r-eye-height2-incr": 0.24,
            "eyes/l-eye-epicanthus-in": 0.26,
            "eyes/r-eye-epicanthus-in": 0.26,
            "eyes/l-eye-corner2-up": 0.32,
            "eyes/r-eye-corner2-up": 0.32,
            "forehead/forehead-scale-vert-incr": 0.24,
            "asym/asym-brown-2-r": 0.20,
            # Warm playful asymmetric smirk!
            "expression/mouth-corner-puller": 0.32,
            "expression/mouth-upward-retraction": 0.14,
            "expression/eyebrows-left-extern-up": 0.34,
            "expression/eyebrows-right-down": 0.12,
            "expression/eye-left-opened-up": 0.18,
            "expression/eye-right-opened-up": 0.14,
        },
    },
    "sylvae": {
        "description": "Tall noble elf — angular face, aquiline nose, pointed ears, serene hooded gaze",
        "gender_style": "female",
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
        "gender_style": "female",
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
    "marcus": {
        "description": "Broad-jawed athletic male hero — strong V-taper, thick neck, square jawline, brow ridge",
        "gender_style": "male",
        "phenotype": {"gender": 1.0, "age": 0.54, "muscle": 0.80, "weight": 0.48, "height": 0.72, "proportions": 0.62, "cupsize": 0.0, "firmness": 0.8},
        "race": {"caucasian": 0.62, "african": 0.24, "asian": 0.14},
        "targets": {
            "head/head-square": 0.72,
            "chin/chin-width-incr": 0.55,
            "chin/chin-bones-incr": 0.48,
            "chin/chin-jaw-drop-incr": 0.28,
            "chin/chin-prominent-incr": 0.40,
            "chin/chin-cleft-incr": 0.32,
            "cheek/l-cheek-bones-incr": 0.48,
            "cheek/r-cheek-bones-incr": 0.48,
            "nose/nose-scale-depth-incr": 0.34,
            "nose/nose-width2-incr": 0.22,
            "nose/nose-hump-incr": 0.26,
            "eyebrows/eyebrows-trans-down": 0.48,
            "eyebrows/eyebrows-trans-forward": 0.38,
            "eyes/l-eye-height2-decr": 0.28,
            "eyes/r-eye-height2-decr": 0.28,
            # Real masculine V-taper anatomy!
            "torso/measure-shoulder-dist-incr": 0.72,
            "torso/measure-frontchest-dist-incr": 0.58,
            "torso/measure-hips-circ-decr": 0.48,
            "hip/hip-scale-horiz-decr": 0.42,
            "neck/measure-neck-circ-incr": 0.52,
            "arms/l-upperarm-shoulder-muscle-incr": 0.68,
            "arms/r-upperarm-shoulder-muscle-incr": 0.68,
            "arms/l-upperarm-muscle-incr": 0.58,
            "arms/r-upperarm-muscle-incr": 0.58,
            "arms/l-lowerarm-muscle-incr": 0.44,
            "arms/r-lowerarm-muscle-incr": 0.44,
            "legs/l-upperleg-muscle-incr": 0.48,
            "legs/r-upperleg-muscle-incr": 0.48,
            "asym/asym-brown-1-l": 0.18,
            "expression/mouth-corner-puller": 0.16,
            "expression/eyebrows-right-extern-up": 0.14,
        },
    },
    "nia": {
        "description": "Radiant African heroine — high sculpted cheekbones, full lips, warm confident smile",
        "gender_style": "female",
        "phenotype": {"gender": 0.0, "age": 0.48, "muscle": 0.50, "weight": 0.46, "height": 0.62, "proportions": 0.66},
        "race": {"caucasian": 0.06, "african": 0.90, "asian": 0.04},
        "targets": {
            "head/head-oval": 0.48,
            "cheek/l-cheek-bones-incr": 0.68,
            "cheek/r-cheek-bones-incr": 0.68,
            "cheek/l-cheek-volume-incr": 0.24,
            "cheek/r-cheek-volume-incr": 0.24,
            "mouth/mouth-lowerlip-volume-incr": 0.62,
            "mouth/mouth-upperlip-volume-incr": 0.54,
            "mouth/mouth-cupidsbow-incr": 0.45,
            "nose/nose-width1-incr": 0.28,
            "nose/nose-nostrils-width-incr": 0.22,
            "eyes/l-eye-scale-incr": 0.34,
            "eyes/r-eye-scale-incr": 0.34,
            "eyes/l-eye-corner2-up": 0.26,
            "eyes/r-eye-corner2-up": 0.26,
            "asym/asym-cheek-1-r": 0.14,
            "expression/mouth-corner-puller": 0.42,
            "expression/eyebrows-left-extern-up": 0.24,
        },
    },
    "kai": {
        "description": "Sharp lean male rogue — angular jaw, hooded eyes, agile athletic build, knowing smirk",
        "gender_style": "male",
        "phenotype": {"gender": 0.95, "age": 0.46, "muscle": 0.68, "weight": 0.34, "height": 0.62, "proportions": 0.66, "cupsize": 0.0, "firmness": 0.75},
        "race": {"caucasian": 0.34, "african": 0.06, "asian": 0.60},
        "targets": {
            "head/head-diamond": 0.46,
            "head/head-square": 0.38,
            "chin/chin-bones-incr": 0.42,
            "chin/chin-prominent-incr": 0.32,
            "chin/chin-width-incr": 0.20,
            "cheek/l-cheek-bones-incr": 0.60,
            "cheek/r-cheek-bones-incr": 0.60,
            "cheek/l-cheek-volume-decr": 0.36,
            "cheek/r-cheek-volume-decr": 0.36,
            "eyes/l-eye-height2-decr": 0.30,
            "eyes/r-eye-height2-decr": 0.30,
            "eyes/l-eye-corner2-up": 0.36,
            "eyes/r-eye-corner2-up": 0.36,
            "nose/nose-width1-decr": 0.32,
            "eyebrows/eyebrows-angle-down": 0.32,
            "eyebrows/eyebrows-trans-down": 0.34,
            "eyebrows/eyebrows-trans-forward": 0.26,
            "torso/measure-shoulder-dist-incr": 0.52,
            "torso/measure-hips-circ-decr": 0.44,
            "hip/hip-scale-horiz-decr": 0.38,
            "neck/measure-neck-circ-incr": 0.32,
            "arms/l-upperarm-shoulder-muscle-incr": 0.42,
            "arms/r-upperarm-shoulder-muscle-incr": 0.42,
            "expression/mouth-corner-puller": 0.18,
            "expression/eyebrows-right-extern-up": 0.28,
            "expression/eye-left-slit": 0.16,
        },
    },
    "elder": {
        "description": "Dignified male sage mentor — weathered lines, strong brow, broad frame, calm wise smile",
        "gender_style": "male",
        "phenotype": {"gender": 1.0, "age": 0.88, "muscle": 0.52, "weight": 0.48, "height": 0.60, "proportions": 0.54, "cupsize": 0.0, "firmness": 0.5},
        "race": {"caucasian": 0.55, "african": 0.20, "asian": 0.25},
        "targets": {
            "head/head-age-incr": 0.72,
            "head/head-rectangular": 0.44,
            "cheek/l-cheek-volume-decr": 0.28,
            "cheek/r-cheek-volume-decr": 0.28,
            "chin/chin-width-incr": 0.38,
            "chin/chin-bones-incr": 0.36,
            "chin/chin-jaw-drop-incr": 0.22,
            "nose/nose-scale-vert-incr": 0.28,
            "nose/nose-hump-incr": 0.34,
            "mouth/mouth-laugh-lines-in": 0.48,
            "eyebrows/eyebrows-trans-down": 0.34,
            "eyebrows/eyebrows-trans-forward": 0.30,
            "torso/measure-shoulder-dist-incr": 0.42,
            "torso/measure-hips-circ-decr": 0.30,
            "neck/measure-neck-circ-incr": 0.34,
            "expression/mouth-corner-puller": 0.20,
            "expression/eyebrows-left-inner-up": 0.20,
            "expression/eye-left-slit": 0.14,
            "expression/eye-right-slit": 0.14,
        },
    },
    "darius": {
        "description": "Tall athletic Black male vanguard — sculpted cheekbones, strong jaw, heroic V-taper",
        "gender_style": "male",
        "phenotype": {"gender": 1.0, "age": 0.52, "muscle": 0.86, "weight": 0.46, "height": 0.76, "proportions": 0.64, "cupsize": 0.0, "firmness": 0.85},
        "race": {"caucasian": 0.06, "african": 0.90, "asian": 0.04},
        "targets": {
            "head/head-square": 0.60,
            "chin/chin-width-incr": 0.48,
            "chin/chin-bones-incr": 0.52,
            "chin/chin-prominent-incr": 0.36,
            "cheek/l-cheek-bones-incr": 0.64,
            "cheek/r-cheek-bones-incr": 0.64,
            "nose/nose-width1-incr": 0.32,
            "nose/nose-nostrils-width-incr": 0.26,
            "mouth/mouth-lowerlip-volume-incr": 0.34,
            "mouth/mouth-upperlip-volume-incr": 0.24,
            "eyebrows/eyebrows-trans-down": 0.46,
            "eyebrows/eyebrows-trans-forward": 0.34,
            "torso/measure-shoulder-dist-incr": 0.80,
            "torso/measure-frontchest-dist-incr": 0.64,
            "torso/measure-hips-circ-decr": 0.54,
            "hip/hip-scale-horiz-decr": 0.48,
            "neck/measure-neck-circ-incr": 0.56,
            "arms/l-upperarm-shoulder-muscle-incr": 0.76,
            "arms/r-upperarm-shoulder-muscle-incr": 0.76,
            "arms/l-upperarm-muscle-incr": 0.66,
            "arms/r-upperarm-muscle-incr": 0.66,
            "legs/l-upperleg-muscle-incr": 0.58,
            "legs/r-upperleg-muscle-incr": 0.58,
            "expression/mouth-corner-puller": 0.16,
        },
    },
    "knight": {
        "description": "Broad heroic male paladin — heavy jaw, commanding brow ridge, powerful shoulders",
        "gender_style": "male",
        "phenotype": {"gender": 1.0, "age": 0.58, "muscle": 0.90, "weight": 0.56, "height": 0.78, "proportions": 0.60, "cupsize": 0.0, "firmness": 0.85},
        "race": {"caucasian": 0.82, "african": 0.10, "asian": 0.08},
        "targets": {
            "head/head-rectangular": 0.62,
            "head/head-square": 0.55,
            "chin/chin-width-incr": 0.66,
            "chin/chin-bones-incr": 0.62,
            "chin/chin-jaw-drop-incr": 0.34,
            "chin/chin-cleft-incr": 0.40,
            "eyebrows/eyebrows-trans-down": 0.56,
            "eyebrows/eyebrows-trans-forward": 0.48,
            "nose/nose-hump-incr": 0.34,
            "nose/nose-scale-depth-incr": 0.30,
            "torso/measure-shoulder-dist-incr": 0.90,
            "torso/measure-frontchest-dist-incr": 0.76,
            "torso/measure-hips-circ-decr": 0.52,
            "hip/hip-scale-horiz-decr": 0.44,
            "neck/measure-neck-circ-incr": 0.72,
            "arms/l-upperarm-shoulder-muscle-incr": 0.88,
            "arms/r-upperarm-shoulder-muscle-incr": 0.88,
            "arms/l-upperarm-muscle-incr": 0.78,
            "arms/r-upperarm-muscle-incr": 0.78,
            "arms/l-lowerarm-muscle-incr": 0.62,
            "arms/r-lowerarm-muscle-incr": 0.62,
            "legs/l-upperleg-muscle-incr": 0.64,
            "legs/r-upperleg-muscle-incr": 0.64,
        },
    },
    "brute": {
        "description": "Imposing heavily muscled male brawler — thick neck, wide chest, rugged square skull",
        "gender_style": "male",
        "phenotype": {"gender": 1.0, "age": 0.64, "muscle": 1.0, "weight": 0.72, "height": 0.80, "proportions": 0.48, "cupsize": 0.0, "firmness": 0.7},
        "race": {"caucasian": 0.54, "african": 0.26, "asian": 0.20},
        "targets": {
            "head/head-square": 0.82,
            "chin/chin-width-incr": 0.80,
            "chin/chin-bones-incr": 0.75,
            "chin/chin-jaw-drop-incr": 0.42,
            "chin/chin-prognathism-incr": 0.36,
            "eyebrows/eyebrows-trans-down": 0.68,
            "eyebrows/eyebrows-trans-forward": 0.58,
            "eyebrows/eyebrows-angle-down": 0.34,
            "nose/nose-width1-incr": 0.34,
            "nose/nose-width2-incr": 0.32,
            "torso/measure-shoulder-dist-incr": 1.0,
            "torso/measure-frontchest-dist-incr": 0.92,
            "torso/measure-hips-circ-decr": 0.35,
            "neck/measure-neck-circ-incr": 0.92,
            "arms/l-upperarm-shoulder-muscle-incr": 1.0,
            "arms/r-upperarm-shoulder-muscle-incr": 1.0,
            "arms/l-upperarm-muscle-incr": 1.0,
            "arms/r-upperarm-muscle-incr": 1.0,
            "arms/l-lowerarm-muscle-incr": 0.84,
            "arms/r-lowerarm-muscle-incr": 0.84,
            "legs/l-upperleg-muscle-incr": 0.85,
            "legs/r-upperleg-muscle-incr": 0.85,
        },
    },
}


PROPORTION_PRESETS: dict[str, dict[str, Any]] = {
    "default": {"phenotype": {}, "targets": {}},
    "heroic": {
        "phenotype": {"height": 0.66, "proportions": 0.78},
        "targets": {
            "legs/measure-upperleg-height-incr": 0.36,
            "legs/measure-lowerleg-height-incr": 0.32,
            "legs/measure-thigh-circ-incr": 0.14,
            "torso/measure-waist-circ-decr": 0.34,
            "torso/measure-hips-circ-incr": 0.22,
            "torso/measure-shoulder-dist-incr": 0.24,
            "head/head-scale-vert-decr": 0.12,
            "head/head-scale-horiz-decr": 0.10,
            "head/head-scale-depth-decr": 0.08,
        },
    },
    "stylized": {
        "phenotype": {"height": 0.68, "proportions": 0.88},
        "targets": {
            "legs/measure-upperleg-height-incr": 0.46,
            "legs/measure-lowerleg-height-incr": 0.40,
            "torso/measure-waist-circ-decr": 0.44,
            "torso/measure-hips-circ-incr": 0.30,
            "torso/measure-shoulder-dist-incr": 0.22,
            "head/head-scale-vert-decr": 0.16,
            "head/head-scale-horiz-decr": 0.12,
            "head/head-scale-depth-decr": 0.10,
        },
    },
    "curvy": {
        "phenotype": {
            "height": 0.66,
            "proportions": 0.86,
            "cupsize": 0.88,
            "firmness": 0.72,
            "weight": 0.56,
            "muscle": 0.44,
        },
        "targets": {
            "legs/measure-upperleg-height-incr": 0.36,
            "legs/measure-lowerleg-height-incr": 0.32,
            "legs/measure-thigh-circ-incr": 0.46,
            "torso/measure-waist-circ-decr": 0.72,
            "torso/measure-hips-circ-incr": 0.68,
            "buttocks/buttocks-volume-incr": 0.62,
            "breast/breast-volume-vert-up": 0.42,
            "breast/breast-point-incr": 0.22,
            "stomach/stomach-tone-incr": 0.45,
            "torso/measure-shoulder-dist-incr": 0.18,
            "head/head-scale-vert-decr": 0.12,
            "head/head-scale-horiz-decr": 0.10,
            "head/head-scale-depth-decr": 0.08,
        },
    },
    "hourglass": {
        "phenotype": {
            "height": 0.66,
            "proportions": 0.88,
            "cupsize": 0.90,
            "firmness": 0.74,
            "weight": 0.55,
            "muscle": 0.46,
        },
        "targets": {
            "legs/measure-upperleg-height-incr": 0.38,
            "legs/measure-lowerleg-height-incr": 0.34,
            "legs/measure-thigh-circ-incr": 0.50,
            "torso/measure-waist-circ-decr": 0.78,
            "torso/measure-hips-circ-incr": 0.74,
            "buttocks/buttocks-volume-incr": 0.68,
            "breast/breast-volume-vert-up": 0.46,
            "breast/breast-point-incr": 0.24,
            "stomach/stomach-tone-incr": 0.48,
            "torso/measure-shoulder-dist-incr": 0.20,
            "head/head-scale-vert-decr": 0.12,
            "head/head-scale-horiz-decr": 0.10,
            "head/head-scale-depth-decr": 0.08,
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
    p.add_argument("--proportions", default="default", help="Named body preset (default|heroic|stylized|curvy|hourglass|slim|muscular|heavy|athletic|brute).")
    p.add_argument("--triangle", default="", help="Continuous body triangle weights: slim:0.2,muscular:0.5,heavy:0.3 (auto-normalized).")
    p.add_argument("--sliders", default="", help="Granular per-part sliders (-1..+1): waist:-0.6,hips:0.7,bust:0.5,shoulders:0.3,belly:-0.4.")
    p.add_argument("--dna", default="", help="Optional saved .dna.json to recalibrate an existing character.")
    p.add_argument("--subdiv", type=int, choices=(0, 1, 2), default=1, help="Base body subdivision level (2 = high-res ~185k verts for aggressive silhouette wrapping!).")
    p.add_argument("--assets", default="", help="Optional comma-separated CC0 .mhclo paths/names (fitted natively via MPFB2!).")
    p.add_argument("--skin-mhmat", default="", help="Optional CC0 skins01 .mhmat path or substring for real 2048x2048 UV PBR skin textures!")
    p.add_argument("--rig", default="", help="Optional MPFB2 rig name (e.g. default, mixamo, game_engine).")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from gintools.body_sliders import load_dna, parse_kv_floats, resolve_body_morph, save_dna

    cfg = IDENTITY_PRESETS[args.preset]
    dna_in = load_dna(args.dna) if (args.dna and Path(args.dna).is_file()) else {}
    gender_str = dna_in.get("gender") or ("male" if float(cfg["phenotype"].get("gender", 0.0)) >= 0.5 else "female")
    tri_in = parse_kv_floats(args.triangle) if args.triangle else dna_in.get("triangle")
    sl_in = dict(dna_in.get("sliders", {}))
    if args.sliders:
        sl_in.update(parse_kv_floats(args.sliders))
    use_sliders = bool(args.triangle or args.sliders or args.dna or args.proportions in ("slim", "muscular", "heavy", "athletic", "brute"))
    prop_cfg = PROPORTION_PRESETS.get(args.proportions, PROPORTION_PRESETS["default"])
    sl_pheno: dict[str, float] = {}
    sl_targets: dict[str, float] = {}
    dna_out: dict[str, Any] = {}
    if use_sliders:
        sl_pheno, sl_targets, dna_out = resolve_body_morph(
            base_preset=(dna_in.get("base_preset") if dna_in and args.proportions == "default" else args.proportions),
            gender=gender_str,
            triangle=tri_in,
            sliders=sl_in or None,
        )
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    macro = TargetService.get_default_macro_info_dict()
    for k, v in cfg["phenotype"].items():
        if k in macro:
            macro[k] = max(0.0, min(1.0, float(v)))
    for k, v in (sl_pheno if use_sliders else prop_cfg.get("phenotype", {})).items():
        if k in macro:
            macro[k] = max(0.0, min(1.0, float(v)))
    if "race" in macro:
        macro["race"] = dict(cfg["race"])
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    human.name = "base"
    target_root = Path(mpfb_mod.__file__).parent / "data" / "targets"

    applied = []
    missed = []
    merged_targets = dict(cfg["targets"])
    for k, v in (sl_targets if use_sliders else prop_cfg.get("targets", {})).items():
        merged_targets[k] = merged_targets.get(k, 0.0) + float(v)
    for key, val in merged_targets.items():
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
    # Extract EXACT anatomical eye centers & radii from MPFB2 helper spheres BEFORE stripping helpers!
    # Convert Blender Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    eye_meta = []
    for vg_name in ("helper-r-eye", "helper-l-eye"):
        vg = human.vertex_groups.get(vg_name)
        if vg is None:
            continue
        idx = vg.index
        pts = [
            human.matrix_world @ v.co
            for v in human.data.vertices
            if any(g.group == idx and g.weight > 0.2 for g in v.groups)
        ]
        if len(pts) >= 4:
            xs = [p.x for p in pts]
            ys = [p.y for p in pts]
            zs = [p.z for p in pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            cz = 0.5 * (min(zs) + max(zs))
            rad = 0.5 * max(max(xs) - min(xs), max(zs) - min(zs))
            # Blender Z-up -> glTF Y-up: (x, z, -y)
            eye_meta.append({"name": vg_name, "center": [round(cx, 5), round(cz, 5), round(-cy, 5)], "radius": round(rad, 5)})
    eye_meta.sort(key=lambda d: d["center"][0])

    # Optional MPFB2 armature rig before fitting clothes (auto weight-transfer!)
    fitted_assets = []
    arm_obj = None
    if args.rig.strip():
        try:
            arm_obj = HumanService.add_builtin_rig(human, args.rig.strip(), import_weights=True)
            if arm_obj is None:
                arm_obj = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
            print("RIG_OK:", arm_obj.name if arm_obj else "none", "bones=", len(arm_obj.data.bones) if arm_obj else 0)
        except Exception as e:
            print("RIG_WARN:", e)

    # Optional real CC0 PBR skin texture (`skins01`) via MPFB2 NodeWrapperGameEngine for glTF export!
    applied_skin = ""
    if args.skin_mhmat.strip():
        from pathlib import Path as _P
        from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
        from bl_ext.blender_org.mpfb.entities.material.mhmaterial import MhMaterial
        from bl_ext.blender_org.mpfb.entities.nodemodel.v2.materials.nodewrappergameengine import NodeWrapperGameEngine

        raw_sk = args.skin_mhmat.strip()
        sp = _P(raw_sk)
        if not sp.is_file():
            sk_root = _P("/home/ginarks/.gintools/assets/library/packs")
            q = raw_sk if raw_sk.endswith(".mhmat") else f"*{raw_sk}*.mhmat"
            hits = sorted(sk_root.rglob(q)) if sk_root.exists() else []
            sp = hits[0] if hits else sp
        if sp.is_file():
            try:
                MaterialService.delete_all_materials(human)
                skin_mat = MaterialService.create_empty_material(f"Skin_{sp.stem}", human)
                mhmat = MhMaterial()
                mhmat.populate_from_mhmat(str(sp))
                NodeWrapperGameEngine.create_instance(skin_mat.node_tree, mhmat=mhmat)
                # Natural living skin response (soft satin, never glossy plastic!)
                for node in skin_mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        if "Roughness" in node.inputs and not node.inputs["Roughness"].is_linked:
                            node.inputs["Roughness"].default_value = 0.56
                        if "Specular IOR Level" in node.inputs:
                            node.inputs["Specular IOR Level"].default_value = 0.34
                applied_skin = sp.stem
                print("SKIN_APPLIED:", sp)
            except Exception as e:
                print("SKIN_WARN:", sp, e)
        else:
            print("SKIN_MISSING:", raw_sk)

    # Optional real CC0 .mhclo assets (artist-sculpted shirts, pants, sweaters, boots, hair, brows, lashes!)
    # Fitted directly onto MPFB2 topology with Delete-masking & GAMEENGINE glTF-ready PBR materials!
    asset_objs = []
    if args.assets.strip():
        from pathlib import Path as _P
        lib_root = _P("/home/ginarks/.gintools/assets/library/packs")
        for raw_a in [x.strip() for x in args.assets.split(",") if x.strip()]:
            ap = _P(raw_a)
            if not ap.is_file():
                hits = sorted(lib_root.rglob(raw_a if raw_a.endswith(".mhclo") else f"*{raw_a}*.mhclo")) if lib_root.exists() else []
                ap = hits[0] if hits else ap
            if not ap.is_file():
                print("ASSET_MISSING:", raw_a)
                continue
            low_p = str(ap).lower()
            if "/hair/" in low_p:
                atype = "Hair"
            elif "eyelash" in low_p or "/lash" in low_p:
                atype = "Eyelashes"
            elif "eyebrow" in low_p or "/brow" in low_p:
                atype = "Eyebrows"
            else:
                atype = "Clothes"
            try:
                ao = HumanService.add_mhclo_asset(
                    str(ap),
                    human,
                    asset_type=atype,
                    subdiv_levels=1,
                    material_type="GAMEENGINE",
                    set_up_rigging=bool(args.rig.strip()),
                    interpolate_weights=bool(args.rig.strip()),
                )
                ao.name = f"Asset_{ap.stem}"
                # Subtle normal-displace layering so pants clear thighs and shirts clear waistbands cleanly
                # while keeping the underlying `Body` 100% intact and modular for outfit swapping!
                low_name = ap.stem.lower()
                # Snug per-garment clearance (prevents floating polo shoulders, kimono puff, or chest creases!)
                if "kimono" in low_name or "dress" in low_name:
                    disp_str = 0.0008
                elif "sweater" in low_name or "jacket" in low_name or "coat" in low_name:
                    disp_str = 0.0042
                elif any(k in low_name for k in ("shirt", "polo", "top", "tunic")):
                    disp_str = 0.0020
                elif any(k in low_name for k in ("boot", "shoe", "flat")):
                    disp_str = 0.0030
                elif any(k in low_name for k in ("pant", "trouser", "jean", "short", "skirt")):
                    disp_str = 0.0020
                else:
                    disp_str = 0.0
                if disp_str > 0.0:
                    dm = ao.modifiers.new("LayerClearance", "DISPLACE")
                    dm.strength = disp_str
                    dm.mid_level = 0.0
                asset_objs.append(ao)
                fitted_assets.append(ap.stem)
            except Exception as e:
                print("ASSET_WARN:", ap.name, e)

    bpy.ops.object.select_all(action="DESELECT")
    human.select_set(True)
    bpy.context.view_layer.objects.active = human
    if "Hide helpers" in human.modifiers:
        bpy.ops.object.modifier_apply(modifier="Hide helpers")
    if args.subdiv > 0:
        sub = human.modifiers.new("SmoothQuad", "SUBSURF")
        sub.levels = int(args.subdiv)
        sub.render_levels = int(args.subdiv)
        bpy.ops.object.modifier_apply(modifier=sub.name)
    bpy.ops.object.shade_smooth()
    for ao in asset_objs:
        ao.select_set(True)
        bpy.context.view_layer.objects.active = ao
        bpy.ops.object.shade_smooth()
    if arm_obj is not None:
        arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = human

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=(arm_obj is None),
        export_skins=(arm_obj is not None),
    )
    meta_p = out_p.with_suffix(".meta.json")
    gender_style = cfg.get("gender_style", "male" if float(cfg["phenotype"].get("gender", 0.5)) >= 0.65 else "female")
    meta_p.write_text(json.dumps({"preset": args.preset, "proportions": args.proportions, "gender_style": gender_style, "skin_mhmat": applied_skin, "fitted_assets": fitted_assets, "eyes": eye_meta}, indent=2), encoding="utf-8")
    print("MPFB_IDENTITY_OK", json.dumps({
        "preset": args.preset,
        "proportions": args.proportions,
        "out": str(out_p),
        "verts": len(human.data.vertices),
        "applied_n": len(applied),
        "missed": missed,
        "skin_mhmat": applied_skin,
        "fitted_assets": fitted_assets,
        "eyes": eye_meta,
    }))
    # Persist Character DNA JSON beside output for future granular slider recalibration!
    if not dna_out:
        _, _, dna_out = resolve_body_morph(
            base_preset=args.proportions,
            gender=gender_str,
        )
    dna_out["identity_preset"] = args.preset
    save_dna(out_p.with_suffix(".dna.json"), dna_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_in_blender())
