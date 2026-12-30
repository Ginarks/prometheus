"""Tests for Phase 4 WebGL Hair-Brush, Outfit Layer & Physics Studio HTML contract."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_build_studio_html_has_real_hair_brush_layers_and_physics() -> None:
    guides = [[[0.0, 1.7, 0.0], [0.02, 1.6, 0.03], [0.03, 1.5, 0.05]]]
    html = build_studio_html("hero.glb", json.dumps(guides))
    assert "hero.glb" in html
    for tab in ("body", "face", "hair", "brush", "outfit"):
        assert f'data-tab="{tab}"' in html
    for b in ("comb", "puff", "flatten", "lengthen", "shorten", "curl"):
        assert f'data-b="{b}"' in html
    assert "Strip to Base" in html
    assert "chest (Flat↔G)" in html
    assert "physics (jiggle)" in html
    assert "chest_flat" in html and "chest_full" in html and "chest_bounce" in html
    assert "hairMeshes.forEach(m=>m.visible=!usingGenerated)" in html
    assert "/save-hair" in html
    assert "Save .hair.json" in html
