"""Tests for WebGL Studio v4: unified top tool bar, body sculpt, fabric customizer, multi-style UV tear brush."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_studio_v4_html_features() -> None:
    html = build_studio_html("female_studio_v3_anim.glb", json.dumps([]))
    assert "female_studio_v3_anim.glb" in html
    # Unified top tool bar (zero conflicting brush modes!)
    for tb in ("tb-orbit", "tb-hair", "tb-body", "tb-tear", "tb-hint"):
        assert f'id="{tb}"' in html
    for tab in ("body", "face", "hair", "sculpt", "layers"):
        assert f'data-tab="{tab}"' in html
    # Paired clean sliders & real cup/cm metrics
    assert "CUP_NAMES" in html and "cupFmt" in html and "cmFmt" in html
    assert "Bust Size" in html and "Bust Shape" in html and "Hourglass Curve" in html
    for preset in ("hourglass", "bombshell", "slim_curvy", "pear_glam", "petite_glam"):
        assert f"{preset}:" in html
    # Physics test buttons + telemetry readout
    assert "btn-test-bounce" in html and "btn-test-shake" in html and "phys-bar" in html
    # Hair sculpt + collision guard + grab ends + graft + remove + freeze + undo/redo
    for b in ("comb", "grab_ends", "puff", "flatten", "lengthen", "cut", "curl", "graft", "remove", "freeze", "unfreeze"):
        assert f'data-hb="{b}"' in html
    assert "pushOutOfHead" in html and "freezeMask" in html and "b-undo" in html and "b-redo" in html
    # Body Sculpt Brush + Symmetry X + Auto-Fit Clothes
    assert "body-brushes" in html
    for bb in ("inflate", "deflate", "grab", "smooth", "pinch"):
        assert f'data-bb="{bb}"' in html
    assert 'id="bb-sym"' in html and 'id="bb-fit"' in html
    # Color & ombre panel
    assert "recolorHairTextures" in html and "hc-swatches" in html
    # Per-garment color/material customizer, 8 procedural net/lace patterns & multi-style UV tear/repair brush
    for fid in ("fab-target", "fab-col", "fab-tint", "fab-swatches", "fab-sel", "pat-sel", "pat-scale", "pat-open", "pat-inv", "fab-rough", "fab-metal"):
        assert f'id="{fid}"' in html
    assert "drawCutoutPattern" in html
    for pat in ("fishnet", "hexnet", "lace_floral", "lace_eyelet", "grid", "stripes", "hearts", "chevron"):
        assert f'value="{pat}"' in html
    assert "paintTearUV" in html and 'id="tear-styles"' in html and "visGarments" in html
    for ts in ("rip", "slash", "hole", "ladder", "repair"):
        assert f'data-ts="{ts}"' in html
    assert 'id="btn-clear-tear"' in html and 'id="btn-save-tear"' in html
    # Solid Z-buffer rendering (zero angle-dependent BLEND disappearing!)
    assert "depthWrite=true" in html and "o.material.transparent=false" in html
    assert "m.alphaTest=0.45; m.transparent=false; m.depthWrite=true;" in html
    assert "en.mat.alphaTest=0.45; en.mat.transparent=false; en.mat.depthWrite=true;" in html
    # Mutually exclusive outfit presets + bidirectional Layers <-> fab-target sync
    assert 'id="out-badge"' in html and "syncOutfitUI" in html and "selectGarmentFn" in html
    for out_id in ("out-naked", "out-bodysuit", "out-dress", "out-glam", "out-all"):
        assert out_id in html
    assert "/save-hair" in html
