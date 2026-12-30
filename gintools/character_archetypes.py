"""Unified 60-30-10 Character Archetypes & PBR Material Harmony (`gintools/character_archetypes.py`).

Single source of truth tying together:
  - 60-30-10 color & roughness contrast palettes (dominant matte cloth / secondary satin leather / focal glossy metal)
  - MPFB2 identity preset & heroic/stylized proportions
  - Curated CC0 `skins01` / `eyebrows01` / `eyelashes01` / `hair01` / clothes / boots / gloves / weapon loadouts
  - `armor_kit` + post-fit `cloth_mod` drape/relax/mask_under finish stack

Allows Prometheus (or a user) to generate cohesive, production-ready characters in ONE word:
    [tool] build_character archetype=ranger | /tmp/ranger.glb
    [tool] build_character archetype=rogue  | /tmp/rogue.glb
    [tool] build_character archetype=paladin | /tmp/paladin.glb
"""

from __future__ import annotations

from typing import Any


# 60% Dominant matte cloth (rough 0.85..0.95)
# 30% Secondary satin leather (rough 0.45..0.68)
# 10% Focal glossy metal & trim (rough 0.24..0.44, metallic 0.72..0.92)
PALETTES_60_30_10: dict[str, dict[str, Any]] = {
    "ranger": {
        "label": "Forest Ranger (matte moss wool / cognac leather / pewter & brass)",
        "wool_srgb": (48, 92, 30),
        "leather_srgb": (96, 48, 22),
        "dark_leather_srgb": (62, 31, 14),
        "steel_srgb": (162, 158, 148),
        "accent_metal_srgb": (196, 152, 68),
        "pants_sat_val": (0.85, 0.72),
    },
    "shadow_rogue": {
        "label": "Shadow Rogue (matte slate wool / oxblood leather / gunmetal & silver)",
        "wool_srgb": (38, 43, 52),
        "leather_srgb": (74, 30, 34),
        "dark_leather_srgb": (38, 30, 34),
        "steel_srgb": (112, 118, 128),
        "accent_metal_srgb": (196, 202, 210),
        "pants_sat_val": (0.38, 0.50),
    },
    "paladin": {
        "label": "Royal Paladin (matte navy wool / saddle leather / bright steel & gold)",
        "wool_srgb": (30, 50, 90),
        "leather_srgb": (82, 46, 24),
        "dark_leather_srgb": (48, 28, 16),
        "steel_srgb": (188, 192, 200),
        "accent_metal_srgb": (218, 178, 72),
        "pants_sat_val": (0.55, 0.60),
    },
    "autumn_warden": {
        "label": "Autumn Warden (matte burgundy wool / chestnut leather / bronze & copper)",
        "wool_srgb": (88, 30, 36),
        "leather_srgb": (104, 58, 28),
        "dark_leather_srgb": (58, 32, 18),
        "steel_srgb": (148, 134, 116),
        "accent_metal_srgb": (198, 122, 74),
        "pants_sat_val": (0.72, 0.66),
    },
}


# End-to-end cohesive character recipes using ONLY verified local CC0 assets!
CHARACTER_ARCHETYPES: dict[str, dict[str, Any]] = {
    "assassin": {
        "description": "Curvy green-hooded assassin — hourglass proportions, emerald eyes, long dark hair, flowing physics cape, leather corset/armor, dagger & sword, fully rigged & animated",
        "preset": "elena",
        "proportions": "curvy",
        "skin_mhmat": "toigo_light_skin_with_natural_makeup",
        "skin_tone": "peach",
        "eye_color": "emerald",
        "hair_color": "raven",
        "style": "asset",
        "garment_style": "cc0",
        "armor_kit": "ranger",
        "theme": "ranger",
        "rig": True,
        "cape_bones": 4,
        "weapon": "crudesword",
        "clips": "idle_breathe,walk_cycle,combat_ready,rom_test",
        "assets": [
            "mindfront_eyebrows_03",
            "mindfront_eyelashes_02",
            "o4saken_long01",
            "cortu_cargo_pants",
            "grinsegold_female_pirate_boots",
            "culturalibre_hero-heroine_gloves_2",
            "o4saken_dagger",
        ],
        "cloth_mod_stack": [
            ("RangerCape", "folds:amp=0.015,freq=5.5;flare:amount=0.08;drape:colliders=Body+cargo_pants,frames=12,pin_top=0.14"),
            ("RangerCowlShoulders", "relax:factor=0.55,iterations=5;inflate:mm=2.0"),
            ("cargo_pants", "mask_under:target=Body,dist=0.018"),
        ],
    },
    "ranger": {
        "description": "Heroic forest ranger heroine — emerald eyes, PBR skin, hooded green cloak, pewter cuirass & leather gear",
        "preset": "elena",
        "proportions": "heroic",
        "skin_mhmat": "toigo_light_skin_with_natural_makeup",
        "skin_tone": "peach",
        "eye_color": "emerald",
        "hair_color": "chestnut",
        "style": "asset",
        "garment_style": "cc0",
        "armor_kit": "ranger",
        "theme": "ranger",
        "assets": [
            "mindfront_eyebrows_03",
            "mindfront_eyelashes_02",
            "o4saken_long01",
            "cortu_cargo_pants",
            "grinsegold_female_pirate_boots",
            "culturalibre_hero-heroine_gloves_2",
            "o4saken_dagger",
        ],
        "cloth_mod_stack": [
            ("RangerCape", "folds:amp=0.015,freq=5.5;flare:amount=0.08;drape:colliders=Body+cargo_pants,frames=12,pin_top=0.14"),
            ("RangerCowlShoulders", "relax:factor=0.55,iterations=5;inflate:mm=2.0"),
            ("cargo_pants", "mask_under:target=Body,dist=0.016"),
        ],
    },
    "rogue": {
        "description": "Elven shadow rogue — pointed ears, amber eyes, french braid, slate cloak, oxblood leather & gunmetal steel",
        "preset": "sylvae",
        "proportions": "heroic",
        "skin_mhmat": "onlytheghosts_young_eurasian_female",
        "skin_tone": "porcelain",
        "eye_color": "amber",
        "hair_color": "raven",
        "style": "asset",
        "garment_style": "cc0",
        "armor_kit": "ranger",
        "theme": "shadow_rogue",
        "assets": [
            "mindfront_eyebrows_01",
            "mindfront_eyelashes_01",
            "elvs_french_braid_variation",
            "cortu_cargo_pants",
            "grinsegold_female_pirate_boots",
            "culturalibre_hero-heroine_gloves_2",
            "o4saken_dagger",
        ],
        "cloth_mod_stack": [
            ("RangerCape", "folds:amp=0.016,freq=6.0;flare:amount=0.10;drape:colliders=Body+cargo_pants,frames=12,pin_top=0.14"),
            ("RangerCowlShoulders", "relax:factor=0.55,iterations=5;inflate:mm=2.0"),
            ("cargo_pants", "mask_under:target=Body,dist=0.016"),
        ],
    },
    "warden": {
        "description": "Radiant autumn warden heroine — bronze PBR skin, blunt bob, burgundy wool cloak, bronze-iron & copper armor",
        "preset": "nia",
        "proportions": "heroic",
        "skin_mhmat": "toigo_light_skin_female_bronze_with_makeup",
        "skin_tone": "espresso",
        "eye_color": "hazel",
        "hair_color": "ebony",
        "style": "asset",
        "garment_style": "cc0",
        "armor_kit": "ranger",
        "theme": "autumn_warden",
        "assets": [
            "mindfront_eyebrows_05",
            "mindfront_eyelashes_03",
            "toigo_blunt_bob_with_bangs",
            "cortu_cargo_pants",
            "grinsegold_female_pirate_boots",
            "culturalibre_hero-heroine_gloves_2",
            "joepal_crude_sword",
        ],
        "cloth_mod_stack": [
            ("RangerCape", "folds:amp=0.015,freq=5.5;flare:amount=0.08;drape:colliders=Body+cargo_pants,frames=12,pin_top=0.14"),
            ("RangerCowlShoulders", "relax:factor=0.55,iterations=5;inflate:mm=2.0"),
            ("cargo_pants", "mask_under:target=Body,dist=0.016"),
        ],
    },
    "paladin": {
        "description": "Broad heroic male paladin — royal navy cloak, bright steel armor, gold trim, saddle leather & sword",
        "preset": "knight",
        "proportions": "heroic",
        "skin_mhmat": "blindsaypatten_uniform_skin_texture",
        "skin_tone": "peach",
        "eye_color": "blue",
        "hair_color": "chestnut",
        "style": "asset",
        "garment_style": "cc0",
        "armor_kit": "ranger",
        "theme": "paladin",
        "assets": [
            "mindfront_eyebrows_09",
            "mindfront_eyelashes_04",
            "cortu_short_messy_hair",
            "toigo_wool_pants",
            "toigo_ankle_boots_male",
            "culturalibre_hero-heroine_gloves_2",
            "joepal_crude_sword",
        ],
        "cloth_mod_stack": [
            ("RangerCape", "folds:amp=0.016,freq=5.0;flare:amount=0.08;drape:colliders=Body+pants_wool,frames=12,pin_top=0.14"),
            ("RangerCowlShoulders", "relax:factor=0.55,iterations=5;inflate:mm=2.0"),
            ("pants_wool", "mask_under:target=Body,dist=0.016"),
        ],
    },
}


def get_theme(theme_name: str = "ranger") -> dict[str, Any]:
    """Return a 60-30-10 PBR color/roughness theme dict (falls back cleanly to `ranger`)."""
    return dict(PALETTES_60_30_10.get((theme_name or "ranger").strip().lower(), PALETTES_60_30_10["ranger"]))


def get_archetype(name: str) -> dict[str, Any]:
    """Return a named archetype recipe or raise `ValueError` with valid choices."""
    key = (name or "").strip().lower()
    if key not in CHARACTER_ARCHETYPES:
        raise ValueError(f"Unknown archetype '{name}'. Valid choices: {', '.join(CHARACTER_ARCHETYPES)}")
    return dict(CHARACTER_ARCHETYPES[key])
