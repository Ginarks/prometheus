"""Tests for WebGL Studio v2: color panel, sculpt+freeze mask, undo/redo, fluid-fabric & 3D physics."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_studio_v2_html_features() -> None:
    html = build_studio_html("female_studio_v1_anim.glb", json.dumps([]))
    assert "female_studio_v1_anim.glb" in html
    for tab in ("body", "face", "hair", "brush", "outfit"):
        assert f'data-tab="{tab}"' in html
    # True luminance-preserving hair color & ombre panel
    assert "hc-root" in html and "hc-tip" in html and "hc-mix" in html and "hc-bright" in html
    assert "recolorHairTextures" in html
    # Working sculpt + freeze/pin mask + undo/redo + live modifiers
    for b in ("comb", "puff", "flatten", "lengthen", "cut", "curl", "freeze", "unfreeze"):
        assert f'data-b="{b}"' in html
    assert "freezeMask" in html and "b-undo" in html and "b-redo" in html and "b-stiff" in html
    assert "hm-vol" in html and "hm-len" in html and "hm-wid" in html and "hm-drp" in html
    # Fluid-fabric & tearable clothing
    for fab in ("silk", "linen", "leather", "lace", "fishnet", "vinyl"):
        assert f'value="{fab}"' in html
    assert "fab-tear" in html and "Strip to Base" in html
    # 3D spring physics coupled to fullness & firmness
    assert "physics (3D jiggle)" in html and "firmVal" in html and "svX" in html and "svZ" in html
    assert "/save-hair" in html
