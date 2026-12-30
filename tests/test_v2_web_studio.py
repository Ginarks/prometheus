"""Tests for WebGL Studio v3: metrics, physics test, collision+graft/remove/grab_ends, UV tear brush."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_studio_v3_html_features() -> None:
    html = build_studio_html("female_studio_v2_anim.glb", json.dumps([]))
    assert "female_studio_v2_anim.glb" in html
    for tab in ("body", "face", "hair", "brush", "outfit"):
        assert f'data-tab="{tab}"' in html
    # Paired clean sliders & real cup/cm metrics
    assert "CUP_NAMES" in html and "cupFmt" in html and "cmFmt" in html
    assert "Bust Size" in html and "Bust Shape" in html and "Hourglass Curve" in html
    for preset in ("hourglass", "bombshell", "slim_curvy", "pear_glam", "petite_glam"):
        assert f"{preset}:" in html
    # Physics test buttons + telemetry readout
    assert "btn-test-bounce" in html and "btn-test-shake" in html and "phys-bar" in html
    # Hair sculpt v3 + collision guard + grab ends + graft + remove + freeze + undo/redo
    for b in ("comb", "grab_ends", "puff", "flatten", "lengthen", "cut", "curl", "graft", "remove", "freeze", "unfreeze"):
        assert f'data-b="{b}"' in html
    assert "pushOutOfHead" in html and "freezeMask" in html and "b-undo" in html and "b-redo" in html
    # Color & ombre panel
    assert "recolorHairTextures" in html and "hc-swatches" in html
    # Per-garment fabric & paintable UV tear/repair brush + outfit presets
    assert "fab-target" in html and "paintTearUV" in html and "btn-tear-brush" in html and "btn-repair-brush" in html
    for out_id in ("out-naked", "out-bodysuit", "out-dress", "out-glam"):
        assert out_id in html
    assert "/save-hair" in html
