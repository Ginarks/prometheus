"""Tests for WebGL Studio v4: unified top tool bar, body sculpt, fabric customizer, multi-style UV tear brush."""
from __future__ import annotations

import json

from gintools.web_studio import build_studio_html


def test_studio_v4_html_features() -> None:
    html = build_studio_html("female_studio_v3_anim.glb", json.dumps([]))
    assert "female_studio_v3_anim.glb" in html
    # Unified top tool bar (zero conflicting brush modes!)
    for tb in ("tb-orbit", "tb-hair", "tb-body", "tb-tear", "tb-fluid", "tb-hint"):
        assert f'id="{tb}"' in html
    for tab in ("body", "face", "hair", "sculpt", "layers"):
        assert f'data-tab="{tab}"' in html
    # Paired clean sliders & real cup/cm metrics + rebalanced distinct silhouettes
    assert "CUP_NAMES" in html and "cupFmt" in html and "cmFmt" in html
    assert "Bust Size" in html and "Bust Shape" in html and "Hourglass Curve" in html
    for preset in ("petite", "slim_flat", "athletic", "slim_curvy", "hourglass", "bombshell", "pear", "voluptuous", "tall_model"):
        assert f"{preset}:" in html
    # Physics test buttons + telemetry readout
    assert "btn-test-bounce" in html and "btn-test-shake" in html and "phys-bar" in html
    # Hair sculpt + collision guard + grab ends + graft + remove + freeze + undo/redo
    for b in ("comb", "grab_ends", "puff", "flatten", "lengthen", "cut", "curl", "graft", "remove", "freeze", "unfreeze"):
        assert f'data-hb="{b}"' in html
    assert "pushOutOfHead" in html and "freezeMask" in html and "b-undo" in html and "b-redo" in html
    # Body Sculpt Brush + Symmetry X + Auto-Fit Clothes + per-vertex vMoved guard + node-name matcher
    assert "body-brushes" in html and "isBodyName" in html and "let vMoved=false;" in html
    for bb in ("inflate", "deflate", "grab", "smooth", "pinch"):
        assert f'data-bb="{bb}"' in html
    assert 'id="bb-sym"' in html and 'id="bb-fit"' in html
    # Per-part granular FX / Water / Gel / Wet / Chrome / Hologram FX + Fluid brushes + transparency/swatches
    assert 'id="fluid-styles"' in html and 'id="fl-hint"' in html and "w.wetAmt" in html and "paintFluidUV" in html and 'id="btn-soak-all"' in html and 'id="btn-dry-all"' in html
    assert 'id="hair-styles"' in html and "setActiveHair" in html
    for fl in ("water", "sweat", "slime", "dry"):
        assert f'data-fl="{fl}"' in html
    # Unified Surface & FX card (single Target, single Color, Thickness up top, ZERO duplicate fx-target/fx-col/fx-rough!)
    assert 'id="fx-target"' not in html and 'id="fx-col"' not in html and 'id="fx-rough"' not in html and 'id="fx-metal"' not in html
    assert "Surface &amp; FX (Unified)" in html
    assert 'id="fx-modes"' in html and "applyCharacterFX" in html and "meshFxMap" in html
    for fxid in ("fx-op", "fx-xray", "fx-coat", "fx-glow", "fx-wob", "fx-wspd"):
        assert f'id="{fxid}"' in html
    for fx in ("normal", "water", "gel", "wet", "chrome", "holo"):
        assert f'data-fx="{fx}"' in html
    # Per-garment color/material customizer, Fabric Thickness, TRUE seamless tileable woven fishnet/lace engine & live tear preview
    for fid in ("fab-target", "fab-col", "fab-tint", "fab-swatches", "fab-sel", "pat-col-on", "pat-col", "pat-sel", "pat-presets", "pat-sx", "pat-sy", "pat-ox", "pat-oy", "pat-rot", "pat-lw", "pat-open", "pat-cut", "pat-inv", "fab-rough", "fab-metal", "fab-thick"):
        assert f'id="{fid}"' in html
    assert "drawCutoutPattern" in html and "updateGarmentAlphaComposite" in html and "en.patTex.repeat.set(sx, sy);" in html and 'id="tear-prev"' in html and 'id="btn-test-rip"' in html
    for pp in ("micro", "classic", "jumbo", "hex", "flace", "pinstripe"):
        assert f'data-pp="{pp}"' in html
    for pat in ("fishnet", "hexnet", "lace_floral", "lace_eyelet", "grid", "stripes", "hearts", "chevron"):
        assert f'value="{pat}"' in html
    assert "paintTearUV" in html and 'id="tear-styles"' in html and "visGarments" in html
    for ts in ("rip", "slash", "hole", "ladder", "repair"):
        assert f'data-ts="{ts}"' in html
    assert 'id="btn-clear-tear"' in html and 'id="btn-save-tear"' in html
    # Solid Z-buffer rendering (zero angle-dependent BLEND disappearing!) + non-destructive pattern x tear x Water/Gel/Chrome FX
    assert "depthWrite=true" in html and "o.material.transparent=false" in html
    # Iris-only live Eye Color CanvasTexture generator + custom color picker (keeps sclera off-white!)
    assert 'id="eye-col"' in html and "makeIrisTexture" in html and "applyEyeColor" in html and "origEyeMaps" in html
    # Male counterpart support: independent Beard switcher, MALE_BODY_PRESETS & dynamic male outfits!
    assert 'id="beard-card"' in html and 'id="beard-styles"' in html and "setActiveBeard" in html and "isBeardName" in html
    assert "MALE_BODY_PRESETS" in html and "hero_v_taper" in html and "out-m-casual" in html and "out-m-suit" in html
    # Intuitive end-user UX polish: char pill, grouped sliders, active preset highlights, 1-click Reset FX!
    assert 'id="char-pill"' in html and 'id="btn-fx-reset"' in html and "markBP" in html and "markFP" in html and "mkGroup" in html
    # Studio v5 polish: floating camera quick-views, turntable, PNG snapshot, panel collapse & shortcuts!
    for uid in ("cam-bar", "btn-turntable", "btn-snap", "btn-hide-hud", "hud-toggle"):
        assert f'id="{uid}"' in html
    assert "focusCamera" in html and "preserveDrawingBuffer:true" in html
    # v63: exact beard/hair matching (catches moustacheviking, faun_beard, scruffy_beard, mhair02!), Skin Tone & live external GLB attachment!
    assert "moust?ache" in html and "mhair\\d*" in html and "BEARD_LABELS" in html and "HAIR_LABELS" in html
    for aid in ("skin-swatches", "skin-col", "att-file", "att-bone", "att-scale", "att-x", "att-y", "att-z", "att-ry", "att-reset", "att-clear", "att-status"):
        assert f'id="{aid}"' in html
    # v64: live in-web CC0 Asset Browser (/assets/list, /assets/load) + Hunyuan3D Image->GLB generator (/assets/generate)!
    for bid in ("ab-q", "ab-pack", "ab-list", "ab-count", "ab-status", "gen-img", "gen-name", "gen-steps", "gen-tex", "btn-gen-3d", "gen-status"):
        assert f'id="{bid}"' in html
    assert "/assets/list" in html and "/assets/load" in html and "/assets/generate" in html
    # v65: real 256x256 PNG thumbnails, live SkinnedMesh skeleton rebind & per-item hide/remove list!
    assert 'id="att-list"' in html and "it.thumb_url" in html and "registerAttachedScene" in html and "bindToBodySkeleton" in html
    # v66+v67: upright world-axis Bone Sockets, Skinned->Socket unlock, TransformControls world gizmo & auto-fit+rig Hunyuan garments!
    for gid in ("gizmo-modes", "att-rx", "att-rz", "att-snap", "gen-fit"):
        assert f'id="{gid}"' in html
    assert "TransformControls" in html and "makeBoneSocket" in html and "convertToSocket" in html and "__updateBoneSockets" in html and "gizmo.setSpace('world')" in html and "fit_mode" in html
    # v68: roll-proof live 15-bone Hand Pose & Finger Grip curl (Open/Relax/Grip/Fist/Point)!
    for hid in ("grip-r", "grip-l", "grip-r-presets", "grip-l-presets"):
        assert f'id="{hid}"' in html
    assert "__applyHandGrips" in html and "GRIP_PROFILES" in html
    # v71: final label audit (no stale Shift+Drag or v4 title), Lighting/Backdrop switchers, Relax Both & Export JSON preset!
    assert "Prometheus 3D Studio v5" in html and "Shift+Drag" not in html
    for lid in ("sel-light", "sel-bg", "btn-export-preset", "btn-grip-reset"):
        assert f'id="{lid}"' in html
    assert "LIGHT_RIGS" in html and "BG_STYLES" in html
    # v72: live Multi-Bone Auto-Skinner (body surface transfer + L/R-safe distance fallback), clothMap registration & Hunyuan weight region!
    for mid in ("mb-mode", "mb-presets", "mb-bones", "mb-falloff", "btn-mb-bind", "mb-status", "gen-region"):
        assert f'id="{mid}"' in html
    for fn in ("bindMultiBone", "registerClothEntry", "unregisterClothEntry", "getAllEditableMeshes", "MB_PRESETS", "findNearestBody", "bindToBodySkeleton"):
        assert fn in html
    assert '<button data-mbp="full" class="out-on">Full Body</button>' in html
    # v73: full wearable parity for live-attached & multi-bone-bound suits (morph sync, #layer-list, sculpt adj, 1-click Edit)!
    for fn in ("transferBodyMorphs", "getBodyRestGrid", "buildMeshAdj", "attLayerRows", 'button[data-tab="layers"]'):
        assert fn in html
    # v74+v77: lossless Move -> Gizmo adjust -> 🔒 Lock preserving 53-bone weights & unambiguous button labels!
    assert "relockSavedSkin" in html and "_savedSkin" in html and "🔒 Lock" in html and "ub.textContent='Move'" in html
    # v75+v76: shared live body THREE.Skeleton instance, auto-hide base outfit on full suit & +4.5mm rest clearance!
    for fn in ("getBodySkinnedMesh", "bindToBodySkeleton", "THREE.AttachedBindMode", "sm.bind(bSkel, bindMatClone)", 'id="att-solo"', "Lock In to 53-Bone Rig"):
        assert fn in html
    # v78: full round-trip Preset JSON v2 (Export + Import + garment_styles + attached meta) & live Game-Ready GLB Export!
    for pid in ("btn-export-preset", "btn-import-preset", "preset-file", "btn-export-glb"):
        assert f'id="{pid}"' in html
    for fn in ("GLTFExporter", "buildPresetPayload", "applyPresetPayload", "exportCharacterGlb", "garmentStyleState"):
        assert fn in html
    # v79: local named Preset Library (with in-house 3D engine thumbnails) & Live In-House Engine Check modal!
    for eid in ("pl-name", "btn-pl-save", "pl-list", "pl-status", "btn-engine-check", "eng-modal", "eng-img", "eng-audit"):
        assert f'id="{eid}"' in html
    for ep in ("/presets/list", "/presets/save", "/presets/load", "/presets/delete", "/engine/check"):
        assert ep in html
    # v80: clean responsive topbar/cam-bar, full keyboard shortcuts, toast feedback & '?' cheatsheet modal!
    for kid in ("btn-kb-help", "kb-modal", "kb-close", "kb-toast"):
        assert f'id="{kid}"' in html
    for fn in ("toggleKbModal", "showToast", "TAB_ORDER", "CAM_ORDER", "TOOL_ORDER"):
        assert fn in html
    assert "m.alphaTest=pCut; m.transparent=isTransFx && op<0.99; m.depthWrite=dw;" in html
    assert "prevAlphaMap=m.material.alphaMap" in html
    assert "globalCompositeOperation='multiply'" in html
    for fval in ("water", "gel", "wet", "chrome", "holo"):
        assert f'<option value="{fval}">' in html
    # Hair soaking enabled (no !isHairName skip!)
    assert "!isHairName(m.name)" not in html
    # Safe Body Sculpt clamp + Laplacian smoothing + Lingerie + mutually exclusive outfit presets
    assert 'id="bb-clamp"' in html and "o.userData.adj=adj;" in html
    assert 'id="out-badge"' in html and "syncOutfitUI" in html and "selectGarmentFn" in html
    for out_id in ("out-naked", "out-lingerie", "out-bodysuit", "out-dress", "out-glam", "out-all"):
        assert out_id in html
    assert "/save-hair" in html
