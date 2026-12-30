"""Tests for Phase 4 WebGL Hair-Brush Studio HTML generation & round-trip contract."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_build_studio_html_has_tabs_brushes_and_save_endpoint() -> None:
    guides = [[[0.0, 1.7, 0.0], [0.02, 1.6, 0.03], [0.03, 1.5, 0.05]]]
    html = build_studio_html("hero.glb", json.dumps(guides))
    assert "hero.glb" in html
    assert "data-tab=\"body\"" in html
    assert "data-tab=\"face\"" in html
    assert "data-tab=\"hair\"" in html
    assert "data-tab=\"brush\"" in html
    for b in ("comb", "puff", "lengthen", "cut", "curl"):
        assert f'data-b="{b}"' in html
    assert "/save-hair" in html
    assert "Save .hair.json" in html
    assert "1.7" in html
