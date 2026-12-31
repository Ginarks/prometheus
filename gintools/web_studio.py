"""Interactive Three.js WebGL Studio v4 (`gintools/web_studio.py`).

Cohesive unified studio with Body Sculpt, Face Modifiers, Hair Sculpt + Freeze + Color,
Per-Garment Bodysuit/Outfit Customizer, and Paintable UV Tear Brush:
  - **Unified Active Tool Badge** (zero conflicting brushes!):
      `Orbit` · `Hair Sculpt` (violet) · `Body Sculpt` (emerald) · `Garment Tear` (pink)
  - **Body Sculpt Brush** (`Inflate`, `Deflate`, `Smooth`, `Pinch`, `Grab`, **`Symmetry X`**)
    that ALSO auto-propagates nearby offsets onto visible tight clothes (`Bodysuit`, `HighSocks`,
    `Dress`, `MiniSkirt`, `HalterTop`)!
  - **Bodysuit / Garment Customizer** (`Layers` tab):
    Per-garment **Color Picker**, **Instant Material Swatches** (Black Latex, Cyber Cyan, Crimson,
    Pearl, Emerald, Gold), **Roughness**, **Metallic**, **Fabric Preset**, AND **Tear Brush**
    styles (`Rip`, `Slash`, `Hole`, `Ladder`) + **Size** + **Repair** + **Clear** + **Save PNG**!
  - **Full Face Tab**: 10 bipolar face sliders + 6 presets (`default`, `sharp`, `soft`, `heroic`,
    `elf`, `rugged`) live on `female_studio_v3_anim.glb`!
  - **Real Hair Sculpting**: `Comb`, `Grab Ends`, `Puff`, `Flatten`, `Lengthen`, `Cut`, `Curl`,
    `Graft +`, `Remove -`, `Freeze`/`Unfreeze`, head/neck collision guard, `Global Stiffness`,
    `Undo`/`Redo`, and vivid luminance-preserving Color & Ombre panel!
  - **Body Tab**: Paired human-readable sliders (`Bust Size` A..G, `Bust Shape`, `Build`, `Waist`,
    `Hourglass Curve`, `Height` cm), feminine presets, `Test Bounce` / `Shake` + live telemetry!
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def build_studio_html(model_filename: str = "model.glb", guides_json: str = "[]") -> str:
    """Return the complete self-contained Three.js WebGL Studio v4 HTML."""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D Studio v5</title>
<style>
:root{{--bg:rgba(12,17,24,.88);--card:rgba(22,30,42,.92);--line:rgba(120,148,180,.22);--accent:#5eead4;--accent2:#66e0a3;--txt:#edf3f9;--muted:#8fa3b8;--shadow:0 10px 30px rgba(0,0,0,.45)}}
body{{margin:0;background:radial-gradient(ellipse at 58% 42%,#1f2b3c 0%,#121822 52%,#0a0e14 100%);color:var(--txt);font-family:Inter,system-ui,-apple-system,sans-serif;overflow:hidden;user-select:none}}
#hud::-webkit-scrollbar{{width:6px}}
#hud::-webkit-scrollbar-track{{background:transparent}}
#hud::-webkit-scrollbar-thumb{{background:rgba(143,163,184,.28);border-radius:99px}}
#hud::-webkit-scrollbar-thumb:hover{{background:rgba(143,163,184,.5)}}
#topbar{{position:fixed;top:10px;left:348px;right:12px;width:fit-content;max-width:calc(100vw - 360px);display:flex;gap:4px;align-items:center;background:var(--bg);backdrop-filter:blur(14px);padding:5px 8px;border-radius:12px;border:1px solid var(--line);box-shadow:var(--shadow);font-size:10.5px;z-index:20;overflow-x:auto;scrollbar-width:none;white-space:nowrap}}
#topbar::-webkit-scrollbar{{display:none}}
#topbar button{{padding:4px 8px;border-radius:7px;font-weight:600;font-size:10.5px;flex-shrink:0}}
#topbar .tool-on{{background:#1e3f38;border-color:#5eead4;color:#ecfffb;box-shadow:0 0 0 1px rgba(94,234,212,.25)}}
#topbar .tool-hair{{background:#3b2c59;border-color:#a78bfa;color:#f6f0ff;box-shadow:0 0 0 1px rgba(167,139,250,.3)}}
#topbar .tool-body{{background:#164234;border-color:#34d399;color:#eafff6;box-shadow:0 0 0 1px rgba(52,211,153,.3)}}
#topbar .tool-tear{{background:#4d1e2f;border-color:#f472b6;color:#ffe6f2;box-shadow:0 0 0 1px rgba(244,114,182,.3)}}
#topbar .tool-fluid{{background:#113b4f;border-color:#38bdf8;color:#e0f7ff;box-shadow:0 0 0 1px rgba(56,189,248,.3)}}
#cam-bar{{position:fixed;bottom:14px;left:calc(50% + 168px);transform:translateX(-50%);max-width:calc(100vw - 364px);display:flex;gap:3px;align-items:center;background:var(--bg);backdrop-filter:blur(14px);padding:4px 7px;border-radius:999px;border:1px solid var(--line);box-shadow:var(--shadow);z-index:20;overflow-x:auto;scrollbar-width:none;white-space:nowrap}}
#cam-bar::-webkit-scrollbar{{display:none}}
#cam-bar button{{padding:4px 8px;border-radius:999px;font-size:10px;font-weight:600;background:transparent;border:1px solid transparent;color:#cbd8e6;flex-shrink:0}}
#cam-bar button:hover{{background:rgba(255,255,255,.07);border-color:rgba(255,255,255,.12);color:#fff}}
#cam-bar button.cam-on{{background:#1e3f38;border-color:#5eead4;color:#ecfffb}}
kbd{{display:inline-block;padding:1px 5px;font-size:9.5px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#ccfbf1;background:rgba(15,23,34,.95);border:1px solid rgba(94,234,212,.35);border-radius:4px;line-height:1.3}}
.kb-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 18px;font-size:11px;color:#dbe8f5}}
.kb-row{{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:3px 0;border-bottom:1px solid rgba(120,148,180,.12)}}
#kb-toast{{position:fixed;bottom:60px;left:calc(50% + 155px);transform:translateX(-50%);background:rgba(12,18,26,.92);border:1px solid rgba(94,234,212,.4);color:#ccfbf1;padding:4px 12px;border-radius:999px;font-size:10.5px;font-weight:600;opacity:0;pointer-events:none;transition:opacity .18s ease;z-index:35}}
#hud-toggle{{position:fixed;top:10px;left:10px;z-index:25;padding:5px 8px;border-radius:8px;background:var(--bg);border:1px solid var(--line);box-shadow:var(--shadow);display:none}}
#hud{{position:fixed;top:10px;left:10px;background:var(--bg);backdrop-filter:blur(16px);padding:12px 13px;border-radius:14px;border:1px solid var(--line);box-shadow:var(--shadow);width:306px;font-size:11.5px;max-height:calc(100vh - 20px);overflow:auto;z-index:20;transition:transform .2s ease,opacity .2s ease}}
#hud.collapsed{{transform:translateX(-330px);opacity:0;pointer-events:none}}
#hud h3{{margin:0 0 8px;font-size:13px;color:var(--accent2);display:flex;justify-content:space-between;align-items:center;letter-spacing:.2px}}
.tabs{{display:flex;gap:3px;margin-bottom:9px;background:rgba(9,13,18,.75);padding:3px;border-radius:10px;border:1px solid rgba(120,148,180,.14)}}
.tabs button{{flex:1;padding:6px 2px;font-size:10.5px;cursor:pointer;background:transparent;border:none;color:var(--muted);border-radius:7px;font-weight:600;transition:.14s}}
.tabs button:hover{{color:#e2edf8;background:rgba(255,255,255,.04)}}
.tabs button.active{{background:linear-gradient(135deg,#1d453b,#1d3b46);color:#eafffb;box-shadow:inset 0 0 0 1px rgba(94,234,212,.3)}}
.card{{background:var(--card);border:1px solid rgba(120,148,180,.16);border-radius:10px;padding:9px 10px;margin:7px 0;box-shadow:inset 0 1px 0 rgba(255,255,255,.03)}}
.card-t{{font-weight:700;font-size:10px;text-transform:uppercase;letter-spacing:.6px;color:#9eb6cf;margin-bottom:6px}}
.srow{{margin:5px 0}}
.srow-top{{display:flex;justify-content:space-between;font-size:10.5px;color:#d2dfec;margin-bottom:2px}}
.srow-val{{color:#7ef0be;font-variant-numeric:tabular-nums;font-weight:600}}
label{{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:6px;font-size:10.5px}}
input[type=range]{{width:100%;accent-color:var(--accent2);margin:0;cursor:pointer}}
label input[type=range]{{width:128px}}
input[type=color]{{width:42px;height:21px;padding:0;border:1px solid #3a4a5e;border-radius:5px;background:none;cursor:pointer}}
select,button{{background:rgba(30,41,56,.92);color:var(--txt);border:1px solid rgba(120,148,180,.28);border-radius:7px;padding:4px 7px;cursor:pointer;font-size:10.5px;transition:.12s}}
button:hover{{border-color:#7ea1c4;background:rgba(42,57,76,.95)}}
button.active-b{{background:#3b3158;border-color:#a78bfa;color:#f4f0ff;font-weight:600}}
button.freeze-b{{background:#193e4e;border-color:#38bdf8;color:#e0f7ff}}
.row{{display:flex;flex-wrap:wrap;gap:4px;margin:5px 0}}
.swatch{{width:21px;height:21px;border-radius:50%;border:1px solid #52657c;padding:0;cursor:pointer}}
.layer-item{{display:flex;align-items:center;gap:6px;margin:3px 0;padding:3px 5px;border-radius:5px;border:1px solid transparent;font-size:11px;cursor:pointer}}
.layer-item.layer-sel{{background:#2d1d2e;border-color:#f472b6;color:#ffe6f2;font-weight:600}}
.layer-tag{{margin-left:auto;font-size:9px;color:#f9a8d4;text-transform:uppercase;letter-spacing:.3px}}
button.out-on{{background:#1b4d3e;border-color:#44e5a0;color:#eafff5;font-weight:700;box-shadow:0 0 0 1px rgba(68,229,160,.35)}}
#out-badge{{font-size:9.5px;color:#93c5fd;margin-left:auto;font-weight:600;text-transform:none;letter-spacing:0}}
#phys-bar{{font-size:10px;color:#93c5fd;font-variant-numeric:tabular-nums;background:#0e141b;padding:4px 6px;border-radius:5px;border:1px solid #223042;margin-top:4px}}
#status{{margin-top:7px;font-size:10.5px;color:#8be9b8;min-height:14px}}
#hint{{font-size:10px;color:var(--muted);line-height:1.35;margin:3px 0}}
#ring{{position:fixed;border:1.8px solid rgba(167,139,250,0.92);border-radius:50%;pointer-events:none;display:none;transform:translate(-50%,-50%);z-index:30}}
</style>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}</script>
</head><body>
<div id="ring"></div>
<button id="hud-toggle" title="Show Studio Panel">Panel &raquo;</button>
<div id="kb-toast"></div>
<div id="topbar">
  <button id="tb-orbit" class="tool-on" title="Orbit Camera (1)">Orbit</button>
  <button id="tb-hair" title="Hair Sculpt Brush (2)">Hair</button>
  <button id="tb-body" title="Body Sculpt Brush (3)">Body</button>
  <button id="tb-tear" title="Garment Tear Brush (4)">Tear</button>
  <button id="tb-fluid" title="Fluid / Soak Brush (5)">Fluids</button>
  <span style="width:1px;height:16px;background:var(--line);margin:0 1px;flex-shrink:0"></span>
  <button id="btn-export-preset" title="Export full Preset JSON (Ctrl+S)">JSON</button>
  <button id="btn-import-preset" title="Import saved Preset JSON">Load</button>
  <input id="preset-file" type="file" accept=".json,application/json" style="display:none">
  <button id="btn-export-glb" style="background:#134e4a;border-color:#5eead4;color:#ccfbf1;font-weight:600" title="Export game-ready .glb (Ctrl+E)">GLB</button>
  <button id="btn-engine-check" style="background:#1e3a5f;border-color:#60a5fa;color:#dbeafe;font-weight:600" title="In-house 3D Engine 4-view Check (E)">Check</button>
  <button id="btn-snap" title="Save PNG Screenshot (P)">Snap</button>
  <button id="btn-kb-help" title="Keyboard Shortcuts (?)" style="padding:4px 7px;color:#93c5fd">?</button>
  <span id="tb-hint" style="color:var(--muted);margin-left:3px;font-size:10px;display:none">Drag to orbit</span>
</div>
<div id="kb-modal" style="display:none;position:fixed;inset:0;z-index:998;background:rgba(6,10,16,.78);backdrop-filter:blur(6px);align-items:center;justify-content:center;padding:24px">
  <div style="max-width:620px;width:100%;background:#0f1722;border:1px solid #304155;border-radius:14px;padding:14px 16px;box-shadow:0 24px 64px rgba(0,0,0,.65)">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px">
      <strong style="color:#7ef0be;font-size:13px">Keyboard Shortcuts — Studio v5</strong>
      <button id="kb-close" style="margin-left:auto;background:#4d1e2f;border-color:#f472b6">Close (Esc)</button>
    </div>
    <div class="kb-grid">
      <div class="kb-row"><span>Tools: Orbit / Hair / Body / Tear / Fluids</span><span><kbd>1</kbd>–<kbd>5</kbd></span></div>
      <div class="kb-row"><span>Cycle Panel Tabs</span><span><kbd>Tab</kbd></span></div>
      <div class="kb-row"><span>Play / Pause Animation</span><span><kbd>Space</kbd></span></div>
      <div class="kb-row"><span>Prev / Next Clip</span><span><kbd>[</kbd> <kbd>]</kbd></span></div>
      <div class="kb-row"><span>Reset Camera (Full Body)</span><span><kbd>R</kbd></span></div>
      <div class="kb-row"><span>Camera Views (Full..Back)</span><span><kbd>Shift+1</kbd>–<kbd>6</kbd></span></div>
      <div class="kb-row"><span>Toggle Turntable Orbit</span><span><kbd>O</kbd></span></div>
      <div class="kb-row"><span>Hide / Show HUD Panel</span><span><kbd>H</kbd></span></div>
      <div class="kb-row"><span>Gizmo Move / Cycle Mode</span><span><kbd>G</kbd> / <kbd>Shift+G</kbd></span></div>
      <div class="kb-row"><span>In-House 3D Engine Check</span><span><kbd>E</kbd></span></div>
      <div class="kb-row"><span>Undo / Redo Sculpt</span><span><kbd>Ctrl+Z</kbd> / <kbd>Ctrl+Shift+Z</kbd></span></div>
      <div class="kb-row"><span>Export JSON Preset</span><span><kbd>Ctrl+S</kbd></span></div>
      <div class="kb-row"><span>Export Game-Ready GLB</span><span><kbd>Ctrl+E</kbd></span></div>
      <div class="kb-row"><span>PNG Snapshot</span><span><kbd>P</kbd></span></div>
      <div class="kb-row"><span>Open Shortcuts Help</span><span><kbd>?</kbd></span></div>
      <div class="kb-row"><span>Close Modal / Orbit Tool</span><span><kbd>Esc</kbd></span></div>
    </div>
  </div>
</div>
<div id="eng-modal" style="display:none;position:fixed;inset:0;z-index:999;background:rgba(6,10,16,.82);backdrop-filter:blur(6px);align-items:center;justify-content:center;padding:24px">
  <div style="max-width:1180px;width:100%;background:#0f1722;border:1px solid #304155;border-radius:12px;padding:12px;box-shadow:0 24px 64px rgba(0,0,0,.6)">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">
      <strong style="color:#7ef0be;font-size:12.5px">In-House 3D Engine Check</strong>
      <span id="eng-meta" style="font-size:10.5px;color:#93c5fd"></span>
      <button id="eng-close" style="margin-left:auto;background:#4d1e2f;border-color:#f472b6">Close</button>
    </div>
    <img id="eng-img" alt="In-house 3D engine contact sheet" style="width:100%;border-radius:8px;background:#0b1017;display:block">
    <div id="eng-audit" style="font-size:10px;color:#cbd8e6;margin-top:7px;font-family:monospace"></div>
  </div>
</div>
<div id="cam-bar">
  <button data-cam="full" class="cam-on" title="Full Body (R)">Full</button>
  <button data-cam="3q">3/4</button>
  <button data-cam="face">Face</button>
  <button data-cam="torso">Torso</button>
  <button data-cam="boots">Boots</button>
  <button data-cam="back">Back</button>
  <span style="width:1px;height:16px;background:var(--line);margin:0 2px"></span>
  <button id="btn-turntable">Turntable</button>
  <span style="width:1px;height:16px;background:var(--line);margin:0 2px"></span>
  <select id="sel-light" title="Lighting preset" style="background:transparent;border:none;color:#cbd8e6;font-size:10px;font-weight:600;padding:2px 4px">
    <option value="studio" style="background:#141c27">Studio Light</option>
    <option value="warm" style="background:#141c27">Warm Sunset</option>
    <option value="cool" style="background:#141c27">Cool Arctic</option>
    <option value="neon" style="background:#141c27">Cyber Neon</option>
    <option value="dramatic" style="background:#141c27">Dramatic Rim</option>
  </select>
  <select id="sel-bg" title="Backdrop" style="background:transparent;border:none;color:#cbd8e6;font-size:10px;font-weight:600;padding:2px 4px">
    <option value="slate" style="background:#141c27">Slate BG</option>
    <option value="dark" style="background:#141c27">Void Black</option>
    <option value="grey" style="background:#141c27">Neutral Grey</option>
    <option value="green" style="background:#141c27">Chroma Green</option>
  </select>
</div>
<div id="hud">
  <h3><span>Prometheus Studio</span><span id="char-pill" style="font-size:9px;color:#93c5fd;background:rgba(15,24,36,.85);border:1px solid rgba(94,234,212,.2);border-radius:999px;padding:1px 7px;margin-left:auto;margin-right:5px">Loading...</span><span id="fps" style="font-size:9.5px;color:var(--muted);margin-right:5px">60fps</span><button id="btn-hide-hud" title="Hide panel" style="padding:1px 5px;font-size:10px">&laquo;</button></h3>
  <div class="tabs">
    <button data-tab="body" class="active">Body</button>
    <button data-tab="face">Face</button>
    <button data-tab="hair">Hair</button>
    <button data-tab="sculpt">Sculpt</button>
    <button data-tab="layers">Layers</button>
  </div>
  <div id="clip-box"></div>
  <div id="tab-body">
    <div class="card"><div class="card-t">Proportions &amp; Metrics</div><div id="body-sliders"></div></div>
    <div class="card"><div class="card-t">Silhouettes</div><div class="row" id="body-presets"></div></div>
    <div class="card">
      <div class="card-t">Preset Library (Saved Locally)</div>
      <div style="display:flex;gap:4px;margin-bottom:5px">
        <input id="pl-name" type="text" placeholder="e.g. hero_tuxedo" style="flex:1;background:#0e141b;color:var(--txt);border:1px solid #304155;border-radius:6px;padding:4px 6px;font-size:10.5px">
        <button id="btn-pl-save" style="background:#134e4a;border-color:#5eead4;font-weight:600">Save</button>
      </div>
      <div id="pl-list" style="display:grid;grid-template-columns:repeat(3,1fr);gap:5px;max-height:170px;overflow:auto"></div>
      <div id="pl-status" style="font-size:9px;color:#93c5fd;margin-top:4px">Thumbnails rendered via our in-house 3D engine</div>
    </div>
    <div class="card">
      <div class="card-t">Skin Tone</div>
      <div class="row" id="skin-swatches"></div>
      <label style="margin-top:4px"><span>Custom Skin Tint</span><input id="skin-col" type="color" value="#ffffff"></label>
    </div>
    <div class="card">
      <div class="card-t">Chest Spring Physics</div>
      <div class="srow"><div class="srow-top"><span>Bounce Intensity</span><span class="srow-val" id="v-phys">75%</span></div><input id="s-phys" type="range" min="0" max="1" step="0.05" value="0.75"></div>
      <div class="row">
        <button id="btn-test-bounce" style="background:#1e3a5f;border-color:#60a5fa">Test Bounce</button>
        <button id="btn-test-shake" style="background:#3b2c59;border-color:#a78bfa">Shake</button>
      </div>
      <div id="phys-bar">acc_y: +0.00 | spring: +0.00 | bounce: +0%</div>
    </div>
  </div>
  <div id="tab-face" style="display:none">
    <div class="card">
      <div class="card-t">Eye Color (Iris Only)</div>
      <div class="row" id="eye-swatches"></div>
      <label style="margin-top:5px"><span>Custom Iris Color</span><input id="eye-col" type="color" value="#3b82f6"></label>
    </div>
    <div class="card"><div class="card-t">Face Presets</div><div class="row" id="face-presets"></div></div>
    <div class="card"><div class="card-t">Facial Features</div><div id="face-sliders"></div></div>
  </div>
  <div id="tab-hair" style="display:none">
    <div class="card">
      <div class="card-t">Base Hairstyle</div>
      <div class="row" id="hair-styles"></div>
    </div>
    <div class="card" id="beard-card" style="display:none">
      <div class="card-t">Facial Hair / Beard</div>
      <div class="row" id="beard-styles"></div>
    </div>
    <div class="card">
      <div class="card-t">Hair Color &amp; Ombre</div>
      <label><span>Root Color</span><input id="hc-root" type="color" value="#3d2418"></label>
      <label><span>Tip Color</span><input id="hc-tip" type="color" value="#8c4e28"></label>
      <label><span>Tint Strength</span><input id="hc-mix" type="range" min="0" max="1" step="0.05" value="0.0"></label>
      <label><span>Brightness</span><input id="hc-bright" type="range" min="0.4" max="2.4" step="0.05" value="1.0"></label>
      <div class="row" id="hc-swatches"></div>
    </div>
    <div class="card">
      <div class="card-t">Hair Modifiers</div>
      <label><span>Volume</span><input id="hm-vol" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Length</span><input id="hm-len" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Width</span><input id="hm-wid" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Droop / Gravity</span><input id="hm-drp" type="range" min="-0.5" max="1.0" step="0.04" value="0"></label>
      <label><span>Opacity</span><input id="hm-op" type="range" min="0.2" max="1.0" step="0.04" value="1.0"></label>
    </div>
  </div>
  <div id="tab-sculpt" style="display:none">
    <div class="card">
      <div class="card-t">Hair Brushes (Drag w/ Hair Tool)</div>
      <div class="row" id="hair-brushes">
        <button data-hb="comb" class="active-b">Comb</button>
        <button data-hb="grab_ends">Grab Ends</button>
        <button data-hb="puff">Puff</button>
        <button data-hb="flatten">Flatten</button>
        <button data-hb="lengthen">Lengthen</button>
        <button data-hb="cut">Cut</button>
        <button data-hb="curl">Curl</button>
        <button data-hb="graft">Graft +</button>
        <button data-hb="remove">Remove -</button>
        <button data-hb="freeze" class="freeze-b">Freeze</button>
        <button data-hb="unfreeze">Unfreeze</button>
      </div>
      <label><span>Stiffness</span><input id="b-stiff" type="range" min="0" max="0.95" step="0.05" value="0.0"></label>
    </div>
    <div class="card">
      <div class="card-t">Body Sculpt Brushes (Drag w/ Body Tool)</div>
      <div class="row" id="body-brushes">
        <button data-bb="inflate" class="active-b">Inflate</button>
        <button data-bb="deflate">Deflate</button>
        <button data-bb="grab">Grab</button>
        <button data-bb="smooth">Smooth</button>
        <button data-bb="pinch">Pinch</button>
      </div>
      <label><span>Symmetry X</span><input id="bb-sym" type="checkbox" checked></label>
      <label><span>Auto-Fit Clothes</span><input id="bb-fit" type="checkbox" checked></label>
      <label><span>Safe Clamp (cm)</span><input id="bb-clamp" type="range" min="2" max="24" step="1" value="9"></label>
    </div>
    <div class="card">
      <div class="card-t">Shared Brush Settings</div>
      <label><span>Size</span><input id="b-rad" type="range" min="0.025" max="0.24" step="0.005" value="0.095"></label>
      <label><span>Strength</span><input id="b-str" type="range" min="0.05" max="1.0" step="0.05" value="0.50"></label>
      <div class="row">
        <button id="b-undo">Undo</button>
        <button id="b-redo">Redo</button>
        <button id="b-clear-freeze">Unfreeze All</button>
        <button id="b-reset">Reset All</button>
        <button id="b-save" style="background:#1f4b38;border-color:#5bd198">Save Sculpt</button>
      </div>
    </div>
  </div>
  <div id="tab-layers" style="display:none">
    <div class="card">
      <div class="card-t" style="display:flex;align-items:center">Outfits <span id="out-badge">Default</span></div>
      <div class="row" id="out-presets">
        <button id="out-naked">Naked</button>
        <button id="out-lingerie">Lingerie</button>
        <button id="out-bodysuit" class="out-on">Bodysuit</button>
        <button id="out-dress">Dress</button>
        <button id="out-glam">Glam</button>
        <button id="out-all">All</button>
      </div>
    </div>
    <div class="card">
      <div class="card-t" style="display:flex;align-items:center">Surface &amp; FX (Unified)<button id="btn-fx-reset" style="margin-left:auto;padding:2px 6px;font-size:9px">Reset FX</button></div>
      <label><span>Target</span><select id="fab-target"><option value="__all__">Whole Character</option></select></label>
      <label><span>Color</span><input id="fab-col" type="color" value="#cc1f2c"></label>
      <label><span>Tint Mix</span><input id="fab-tint" type="range" min="0" max="1" step="0.05" value="0.0"></label>
      <div class="row" id="fab-swatches"></div>
      <label><span>Finish</span>
        <select id="fab-sel">
          <option value="original">Original</option>
          <option value="latex">Glossy Latex</option>
          <option value="silk">Silk Drape</option>
          <option value="vinyl">Cyber Vinyl</option>
          <option value="leather">Leather</option>
          <option value="linen">Linen Matte</option>
          <option value="water">Water / Liquid</option>
          <option value="gel">Gel / Slime</option>
          <option value="wet">Wet Gloss</option>
          <option value="chrome">Chrome Mirror</option>
          <option value="holo">Hologram Wire</option>
        </select>
      </label>
      <div class="row" id="fx-modes">
        <button data-fx="normal" class="out-on">Normal</button>
        <button data-fx="water">Water</button>
        <button data-fx="gel">Gel</button>
        <button data-fx="wet">Wet</button>
        <button data-fx="chrome">Chrome</button>
        <button data-fx="holo">Holo</button>
      </div>
      <label><span>Thickness (mm)</span><input id="fab-thick" type="range" min="0" max="14" step="0.5" value="0"></label>
      <label><span>Roughness</span><input id="fab-rough" type="range" min="0.02" max="1.0" step="0.02" value="0.45"></label>
      <label><span>Metallic</span><input id="fab-metal" type="range" min="0" max="1.0" step="0.02" value="0.08"></label>
      <details style="margin-top:6px"><summary style="cursor:pointer;color:#93c5fd;font-weight:600;font-size:10.5px">FX Fine-Tune (Alpha, Coat, Glow, Wobble)</summary>
        <div class="row" id="fx-swatches" style="margin-top:5px"></div>
        <label><span>Transparency (Alpha)</span><input id="fx-op" type="range" min="0.12" max="1.0" step="0.02" value="0.58"></label>
        <label><span>See-Through (No DepthWrite)</span><input id="fx-xray" type="checkbox" checked></label>
        <label><span>Clearcoat</span><input id="fx-coat" type="range" min="0.0" max="1.0" step="0.05" value="1.0"></label>
        <label><span>Glow</span><input id="fx-glow" type="range" min="0.0" max="1.0" step="0.05" value="0.16"></label>
        <label><span>Wobble Amp</span><input id="fx-wob" type="range" min="0.0" max="0.08" step="0.004" value="0.024"></label>
        <label><span>Wobble Speed</span><input id="fx-wspd" type="range" min="0.5" max="8.0" step="0.2" value="3.2"></label>
      </details>
      <details style="margin-top:6px"><summary style="cursor:pointer;color:#93c5fd;font-weight:600;font-size:10.5px">Net / Lace Pattern</summary>
        <label style="margin-top:4px"><span>Use Custom Net Color</span><input id="pat-col-on" type="checkbox"></label>
        <label><span>Net / Lace Color</span><input id="pat-col" type="color" value="#141418"></label>
        <label style="margin-top:4px"><span>Pattern</span>
          <select id="pat-sel">
            <option value="none">Solid (None)</option>
            <option value="fishnet">Fishnet (Diamond)</option>
            <option value="hexnet">Fishnet (Hex / Honeycomb)</option>
            <option value="lace_floral">Lace (Floral Scallop)</option>
            <option value="lace_eyelet">Lace (Eyelet Dots)</option>
            <option value="grid">Geometric Grid</option>
            <option value="stripes">Vertical Mesh Stripes</option>
            <option value="hearts">Heart Cutouts</option>
            <option value="chevron">Chevron Mesh</option>
          </select>
        </label>
        <div class="row" id="pat-presets">
          <button data-pp="micro">Micro Net</button>
          <button data-pp="classic">Classic Net</button>
          <button data-pp="jumbo">Jumbo Net</button>
          <button data-pp="hex">Hex Mesh</button>
          <button data-pp="flace">French Lace</button>
          <button data-pp="pinstripe">Pinstripe</button>
        </div>
        <label><span>Density X (Tile)</span><input id="pat-sx" type="range" min="1" max="48" step="1" value="12"></label>
        <label><span>Density Y (Tile)</span><input id="pat-sy" type="range" min="1" max="48" step="1" value="12"></label>
        <label><span>Offset X</span><input id="pat-ox" type="range" min="0" max="1" step="0.02" value="0"></label>
        <label><span>Offset Y</span><input id="pat-oy" type="range" min="0" max="1" step="0.02" value="0"></label>
        <label><span>Rotation</span><input id="pat-rot" type="range" min="0" max="180" step="5" value="0"></label>
        <label><span>Thread Width</span><input id="pat-lw" type="range" min="0.06" max="0.90" step="0.02" value="0.22"></label>
        <label><span>Openness</span><input id="pat-open" type="range" min="0.15" max="0.88" step="0.02" value="0.52"></label>
        <label><span>Alpha Cutoff</span><input id="pat-cut" type="range" min="0.10" max="0.90" step="0.05" value="0.45"></label>
        <label><span>Invert Pattern</span><input id="pat-inv" type="checkbox"></label>
      </details>
    </div>
    <div class="card">
      <div class="card-t">Tear &amp; Fluid Brushes (Drag w/ Tear / Fluids)</div>
      <div class="row" id="tear-styles">
        <button data-ts="rip" class="active-b">Rip</button>
        <button data-ts="slash">Slash</button>
        <button data-ts="hole">Hole</button>
        <button data-ts="ladder">Run</button>
        <button data-ts="repair">Repair</button>
      </div>
      <label><span>Tear Size</span><input id="ts-size" type="range" min="4" max="42" step="1" value="16"></label>
      <div style="display:flex;align-items:center;gap:8px;margin:5px 0">
        <canvas id="tear-prev" width="76" height="76" style="border:1px solid #36475a;border-radius:6px;background:#fff"></canvas>
        <div style="display:flex;flex-direction:column;gap:4px;flex:1">
          <button id="btn-test-rip" style="background:#4d1e2f;border-color:#f472b6">Test Rip on Target</button>
          <button id="btn-clear-tear">Clear Tears</button>
          <button id="btn-save-tear" style="background:#1f4b38;border-color:#5bd198">Save Tear Map</button>
        </div>
      </div>
      <div class="row" id="fluid-styles" style="margin-top:6px">
        <button data-fl="water" class="active-b">Soak</button>
        <button data-fl="sweat">Sweat</button>
        <button data-fl="slime">Slime</button>
        <button data-fl="dry">Dry</button>
      </div>
      <div id="fl-hint" style="font-size:9.5px;color:#93c5fd;margin:2px 0">Active brush: Soak — wet sheen + max 30% darken (never black)</div>
      <label><span>Fluid Size</span><input id="fl-size" type="range" min="6" max="42" step="1" value="18"></label>
      <label><span>Wetness</span><input id="fl-amt" type="range" min="0.15" max="1.0" step="0.05" value="0.72"></label>
      <div class="row">
        <button id="btn-soak-all" style="background:#133e52;border-color:#38bdf8">Soak Target</button>
        <button id="btn-dry-all">Dry All</button>
      </div>
    </div>
    <div class="card">
      <div class="card-t" style="display:flex;align-items:center">Live Asset Browser <span id="ab-count" style="margin-left:auto;color:#7ef0be;font-size:9px"></span></div>
      <div style="display:flex;gap:4px;margin-bottom:5px">
        <input id="ab-q" type="text" placeholder="Search sword, helmet, dress…" style="flex:1;background:#0e141b;color:var(--txt);border:1px solid #304155;border-radius:6px;padding:4px 6px;font-size:10.5px">
        <select id="ab-pack" style="width:94px"><option value="">All</option></select>
      </div>
      <div id="ab-list" style="max-height:220px;overflow:auto;display:grid;grid-template-columns:repeat(3,1fr);gap:5px;padding:2px 0"></div>
      <div id="ab-status" style="font-size:9.5px;color:#93c5fd;margin-top:4px">Click any CC0 preview to auto-fit &amp; animate live!</div>
      <details style="margin-top:6px"><summary style="cursor:pointer;color:#f9a8d4;font-weight:600;font-size:10.5px">Generate 3D w/ Hunyuan3D (Image → Live GLB)</summary>
        <input id="gen-img" type="file" accept="image/*" style="width:100%;font-size:10px;color:#cbd8e6;margin:5px 0 3px">
        <label><span>Name</span><input id="gen-name" type="text" value="custom_prop" style="width:128px;background:#0e141b;color:var(--txt);border:1px solid #304155;border-radius:5px;padding:2px 5px;font-size:10px"></label>
        <label><span>Steps</span><input id="gen-steps" type="range" min="12" max="40" step="4" value="20"></label>
        <label><span>Fit &amp; Rig Mode</span>
          <select id="gen-fit">
            <option value="garment">Garment (Auto-Fit + 53 Bones)</option>
            <option value="head">Head / Helmet (Head Bone)</option>
            <option value="prop">Prop / Weapon (Hand R)</option>
            <option value="raw">Raw (Manual Gizmo)</option>
          </select>
        </label>
        <label><span>Weight Region</span>
          <select id="gen-region">
            <option value="full">Full Body (All Bones)</option>
            <option value="jacket">Jacket / Coat</option>
            <option value="torso">Torso / Vest</option>
            <option value="pants">Pants / Legs</option>
            <option value="dress">Dress / Skirt</option>
            <option value="arms">Sleeves / Arms</option>
            <option value="cape">Cape / Cloak</option>
          </select>
        </label>
        <label><span>Paint Texture</span><input id="gen-tex" type="checkbox"></label>
        <button id="btn-gen-3d" style="width:100%;margin-top:4px;background:#4d1e2f;border-color:#f472b6;font-weight:600">Generate &amp; Attach Live</button>
        <div id="gen-status" style="font-size:9.5px;color:#fbcfe8;margin-top:3px">Uses local Hunyuan3D-2.1 (GPU)</div>
      </details>
    </div>
    <div class="card">
      <div class="card-t">Attach External Asset (.glb/.gltf)</div>
      <input id="att-file" type="file" accept=".glb,.gltf" style="width:100%;font-size:10px;color:#cbd8e6;margin-bottom:4px">
      <label><span>Attach Bone</span>
        <select id="att-bone">
          <option value="root">Root (World)</option>
          <option value="head">Head (Helmet/Hat)</option>
          <option value="hand_r">Hand R (Weapon)</option>
          <option value="hand_l">Hand L (Shield/Offhand)</option>
          <option value="spine_03">Back / Spine</option>
          <option value="pelvis">Pelvis / Hip</option>
        </select>
      </label>
      <label><span>Scale</span><input id="att-scale" type="range" min="0.05" max="3.0" step="0.05" value="1.0"></label>
      <label><span>Pos X</span><input id="att-x" type="range" min="-1.2" max="1.2" step="0.01" value="0"></label>
      <label><span>Pos Y</span><input id="att-y" type="range" min="-1.2" max="1.2" step="0.01" value="0"></label>
      <label><span>Pos Z</span><input id="att-z" type="range" min="-1.2" max="1.2" step="0.01" value="0"></label>
      <label><span>Rotate X</span><input id="att-rx" type="range" min="-180" max="180" step="5" value="0"></label>
      <label><span>Rotate Y</span><input id="att-ry" type="range" min="-180" max="180" step="5" value="0"></label>
      <label><span>Rotate Z</span><input id="att-rz" type="range" min="-180" max="180" step="5" value="0"></label>
      <div class="row" id="gizmo-modes">
        <button data-gz="off" class="out-on">Gizmo Off</button>
        <button data-gz="translate">Move</button>
        <button data-gz="rotate">Rotate</button>
        <button data-gz="scale">Scale</button>
      </div>
      <div class="row">
        <button id="att-snap">Snap to Bone</button>
        <button id="att-reset">Reset Transform</button>
        <button id="att-clear" style="background:#4d1e2f;border-color:#f472b6">Detach All</button>
      </div>
      <label style="margin-top:3px"><span>Hide Base Outfit on Full Suit</span><input id="att-solo" type="checkbox" checked></label>
      <div id="att-status" style="font-size:9.5px;color:#93c5fd">No external assets attached</div>
      <div id="att-list" style="margin-top:5px;display:flex;flex-direction:column;gap:3px"></div>
      <details style="margin-top:6px" open><summary style="cursor:pointer;color:#7ef0be;font-weight:600;font-size:10.5px">Multi-Bone Attach (Auto-Skin Live)</summary>
        <div style="font-size:9px;color:#94a3b8;margin:3px 0 4px">Position asset with Gizmo/sliders, pick mode &amp; region, then bind to animate live!</div>
        <label><span>Weight Mode</span>
          <select id="mb-mode">
            <option value="surface">Body Surface Transfer (Best for Suits)</option>
            <option value="distance">Bone Segment Distance (Capes / Props)</option>
          </select>
        </label>
        <div class="row" id="mb-presets" style="flex-wrap:wrap;gap:3px;margin-bottom:4px">
          <button data-mbp="torso">Torso</button>
          <button data-mbp="jacket">Jacket</button>
          <button data-mbp="pants">Pants</button>
          <button data-mbp="dress">Dress</button>
          <button data-mbp="arms">Arms</button>
          <button data-mbp="cape">Cape</button>
          <button data-mbp="full" class="out-on">Full Body</button>
        </div>
        <div id="mb-bones" style="display:flex;flex-wrap:wrap;gap:3px;margin-bottom:5px"></div>
        <label><span>Blend Falloff</span><input id="mb-falloff" type="range" min="1.5" max="5.0" step="0.25" value="3.0"></label>
        <button id="btn-mb-bind" style="width:100%;margin-top:4px;background:#134e4a;border-color:#5eead4;font-weight:600">Bind Multi-Bone Live</button>
        <div id="mb-status" style="font-size:9px;color:#7ef0be;margin-top:3px">Select an attached asset, then click Bind Multi-Bone Live</div>
      </details>
    </div>
    <div class="card">
      <div class="card-t" style="display:flex;align-items:center">Hand Pose &amp; Finger Grip<button id="btn-grip-reset" style="margin-left:auto;padding:2px 6px;font-size:9px">Relax Both</button></div>
      <label><span>Right Hand Curl</span><input id="grip-r" type="range" min="-0.2" max="1.0" step="0.02" value="0.0"></label>
      <div class="row" id="grip-r-presets">
        <button data-gr="open">Open</button>
        <button data-gr="relax" class="out-on">Relax</button>
        <button data-gr="sword">Grip</button>
        <button data-gr="fist">Fist</button>
        <button data-gr="point">Point</button>
      </div>
      <label style="margin-top:4px"><span>Left Hand Curl</span><input id="grip-l" type="range" min="-0.2" max="1.0" step="0.02" value="0.0"></label>
      <div class="row" id="grip-l-presets">
        <button data-gl="open">Open</button>
        <button data-gl="relax" class="out-on">Relax</button>
        <button data-gl="sword">Grip</button>
        <button data-gl="fist">Fist</button>
        <button data-gl="point">Point</button>
      </div>
    </div>
    <div class="card"><div class="card-t">Visible Layers</div><div id="layer-list"></div></div>
  </div>
  <div id="status">Loading {model_filename}…</div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ TransformControls }} from 'three/addons/controls/TransformControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
import {{ GLTFExporter }} from 'three/addons/exporters/GLTFExporter.js';

const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(36, innerWidth/innerHeight, 0.04, 100);
const renderer = new THREE.WebGLRenderer({{antialias:true, alpha:true, preserveDrawingBuffer:true}}); renderer.setPixelRatio(Math.min(2, devicePixelRatio||1)); renderer.setSize(innerWidth, innerHeight); renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.06;
document.body.appendChild(renderer.domElement);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.enableDamping = true; ctl.dampingFactor = 0.07;
const gizmo = new TransformControls(cam, renderer.domElement);
gizmo.setSize(0.72);
gizmo.setSpace('world');
gizmo.addEventListener('dragging-changed', e=>{{ctl.enabled=!e.value;}});
scene.add(gizmo.getHelper ? gizmo.getHelper() : gizmo);
scene.add(new THREE.HemisphereLight(0xeef4ff, 0x2a2f3a, 1.32));
const key = new THREE.DirectionalLight(0xfff4e6, 2.25); key.position.set(2.2,4.2,3.1); scene.add(key);
const fill = new THREE.DirectionalLight(0xc7ddff, 0.65); fill.position.set(-2.6,1.6,1.8); scene.add(fill);
const rim = new THREE.DirectionalLight(0x88b8ff, 1.25); rim.position.set(-1.8,2.4,-3.2); scene.add(rim);
const grid = new THREE.GridHelper(4.5, 18, 0x3b4d63, 0x222e3d); grid.material.transparent=true; grid.material.opacity=0.52; scene.add(grid);

// Camera Quick-Views, Turntable, Snapshot & Panel Collapse!
let camGoal=null, turntableOn=false;
const camPosGoal=new THREE.Vector3(), camTgtGoal=new THREE.Vector3();
function focusCamera(mode){{
  const h=rootObj?((new THREE.Box3().setFromObject(rootObj)).max.y||1.7):1.7;
  const presets={{
    full:{{p:[0.28,h*0.56,h*2.05],t:[0,h*0.50,0]}},
    '3q':{{p:[h*0.82,h*0.58,h*1.65],t:[0,h*0.52,0]}},
    face:{{p:[0.09,h*0.90,h*0.42],t:[0,h*0.885,0.02]}},
    torso:{{p:[0.24,h*0.72,h*0.76],t:[0,h*0.70,0.0]}},
    boots:{{p:[0.24,h*0.18,h*0.68],t:[0,h*0.11,0.02]}},
    back:{{p:[-0.22,h*0.58,-h*1.95],t:[0,h*0.52,0]}},
  }};
  const pr=presets[mode]||presets.full;
  camPosGoal.set(...pr.p); camTgtGoal.set(...pr.t); camGoal=true;
  document.querySelectorAll('#cam-bar button[data-cam]').forEach(b=>b.classList.toggle('cam-on',b.dataset.cam===mode));
}}
document.querySelectorAll('#cam-bar button[data-cam]').forEach(b=>b.onclick=()=>focusCamera(b.dataset.cam));
const btnTT=document.getElementById('btn-turntable');
if(btnTT) btnTT.onclick=()=>{{turntableOn=!turntableOn; btnTT.classList.toggle('cam-on',turntableOn); setStatus(turntableOn?'Turntable ON':'Turntable OFF');}};
const btnSnap=document.getElementById('btn-snap');
if(btnSnap) btnSnap.onclick=()=>{{renderer.render(scene,cam); const a=document.createElement('a'); a.download='prometheus_character.png'; a.href=renderer.domElement.toDataURL('image/png'); a.click(); setStatus('Saved PNG snapshot');}};
const selLight=document.getElementById('sel-light'), selBg=document.getElementById('sel-bg');
const LIGHT_RIGS={{
  studio:{{key:[0xfff4e6,2.25],fill:[0xc7ddff,0.65],rim:[0x88b8ff,1.25]}},
  warm:{{key:[0xffb878,2.65],fill:[0xffd6b8,0.55],rim:[0x8ea8ff,1.10]}},
  cool:{{key:[0xdceeff,2.20],fill:[0x9ec5fe,0.85],rim:[0x67e8f9,1.50]}},
  neon:{{key:[0xf472b6,2.20],fill:[0x22d3ee,1.15],rim:[0xa78bfa,2.10]}},
  dramatic:{{key:[0xfff0dc,2.85],fill:[0x334155,0.22],rim:[0x60a5fa,2.20]}},
}};
if(selLight) selLight.onchange=()=>{{const r=LIGHT_RIGS[selLight.value]||LIGHT_RIGS.studio; key.color.setHex(r.key[0]); key.intensity=r.key[1]; fill.color.setHex(r.fill[0]); fill.intensity=r.fill[1]; rim.color.setHex(r.rim[0]); rim.intensity=r.rim[1]; setStatus('Lighting: '+selLight.value);}};
const BG_STYLES={{
  slate:'radial-gradient(ellipse at 58% 42%,#1f2b3c 0%,#121822 52%,#0a0e14 100%)',
  dark:'#06080c',
  grey:'radial-gradient(ellipse at 58% 42%,#525a66 0%,#353b45 65%,#22272e 100%)',
  green:'#00b140',
}};
if(selBg) selBg.onchange=()=>{{document.body.style.background=BG_STYLES[selBg.value]||BG_STYLES.slate; grid.visible=(selBg.value!=='green'); setStatus('Backdrop: '+selBg.value);}};
const hudEl=document.getElementById('hud'), hudTog=document.getElementById('hud-toggle'), btnHide=document.getElementById('btn-hide-hud'), topBarEl=document.getElementById('topbar'), camBarEl=document.getElementById('cam-bar');
function setHudVis(show){{
  hudEl.classList.toggle('collapsed',!show);
  hudTog.style.display=show?'none':'block';
  topBarEl.style.left=show?'348px':'94px';
  topBarEl.style.maxWidth=show?'calc(100vw - 360px)':'calc(100vw - 108px)';
  camBarEl.style.left=show?'calc(50% + 168px)':'50%';
  camBarEl.style.maxWidth=show?'calc(100vw - 364px)':'calc(100vw - 24px)';
  const toastEl=document.getElementById('kb-toast');
  if(toastEl) toastEl.style.left=show?'calc(50% + 155px)':'50%';
}}
if(btnHide) btnHide.onclick=()=>setHudVis(false);
if(hudTog) hudTog.onclick=()=>setHudVis(true);
const kbModal=document.getElementById('kb-modal'), kbHelpBtn=document.getElementById('btn-kb-help'), kbCloseBtn=document.getElementById('kb-close'), kbToast=document.getElementById('kb-toast');
let _toastTimer=null;
function showToast(msg){{
  if(!kbToast) return;
  kbToast.textContent=msg; kbToast.style.opacity='1';
  if(_toastTimer) clearTimeout(_toastTimer);
  _toastTimer=setTimeout(()=>{{kbToast.style.opacity='0';}},1350);
}}
function toggleKbModal(force){{
  if(!kbModal) return;
  const open=(force!==undefined)?Boolean(force):(kbModal.style.display!=='flex');
  kbModal.style.display=open?'flex':'none';
}}
if(kbHelpBtn) kbHelpBtn.onclick=()=>toggleKbModal(true);
if(kbCloseBtn) kbCloseBtn.onclick=()=>toggleKbModal(false);
if(kbModal) kbModal.onclick=(ev)=>{{if(ev.target===kbModal) toggleKbModal(false);}};
const TAB_ORDER=['body','face','hair','sculpt','layers'];
const CAM_ORDER=['full','3q','face','torso','boots','back'];
const TOOL_ORDER=['orbit','hair','body','tear','fluid'];
addEventListener('keydown',e=>{{
  const k=(e.key||'').toLowerCase();
  if(k==='escape'){{
    const em=document.getElementById('eng-modal');
    if(em && em.style.display==='flex'){{em.style.display='none'; return;}}
    if(kbModal && kbModal.style.display==='flex'){{toggleKbModal(false); return;}}
    const gOff=document.querySelector('#gizmo-modes button[data-gz="off"]'); if(gOff) gOff.click();
    if(typeof setTool==='function') setTool('orbit');
    showToast('Orbit');
    return;
  }}
  if(e.ctrlKey || e.metaKey){{
    if(k==='s'){{e.preventDefault(); document.getElementById('btn-export-preset')?.click(); showToast('Exported JSON preset'); return;}}
    if(k==='e'){{e.preventDefault(); document.getElementById('btn-export-glb')?.click(); showToast('Exporting GLB…'); return;}}
    if(k==='z' && !e.shiftKey){{e.preventDefault(); document.getElementById('b-undo')?.click(); showToast('Undo'); return;}}
    if((k==='z' && e.shiftKey) || k==='y'){{e.preventDefault(); document.getElementById('b-redo')?.click(); showToast('Redo'); return;}}
    return;
  }}
  if(e.target && /input|select|textarea/i.test(e.target.tagName)) return;
  if(e.key==='?' || e.key==='F1'){{e.preventDefault(); toggleKbModal(); return;}}
  if(e.shiftKey && ['1','2','3','4','5','6'].includes(e.key)){{
    const cm=CAM_ORDER[(+e.key)-1];
    if(cm){{focusCamera(cm); showToast('Camera: '+cm.toUpperCase());}}
    return;
  }}
  if(!e.shiftKey && ['1','2','3','4','5'].includes(e.key)){{
    const tl=TOOL_ORDER[(+e.key)-1];
    if(tl && typeof setTool==='function'){{setTool(tl); showToast('Tool: '+tl.toUpperCase());}}
    return;
  }}
  if(e.key==='Tab'){{
    e.preventDefault();
    const curBtn=document.querySelector('.tabs button.active');
    const curIdx=curBtn?TAB_ORDER.indexOf(curBtn.dataset.tab):0;
    const nxt=TAB_ORDER[(curIdx+1)%TAB_ORDER.length];
    document.querySelector(`.tabs button[data-tab="${{nxt}}"]`)?.click();
    showToast('Tab: '+nxt.toUpperCase());
    return;
  }}
  if(k==='r'){{focusCamera('full'); showToast('Camera: Full Body');}}
  else if(k==='h'){{setHudVis(hudEl.classList.contains('collapsed')); showToast(hudEl.classList.contains('collapsed')?'Panel Hidden':'Panel Shown');}}
  else if(k==='o'){{document.getElementById('btn-turntable')?.click(); showToast('Turntable');}}
  else if(k==='p'){{document.getElementById('btn-snap')?.click(); showToast('Snapshot saved');}}
  else if(k==='e'){{document.getElementById('btn-engine-check')?.click(); showToast('Running Engine Check…');}}
  else if(k==='g'){{
    if(e.shiftKey){{
      const gModes=['translate','rotate','scale','off'];
      const cur=document.querySelector('#gizmo-modes button.out-on')?.dataset?.gz||'off';
      const nxt=gModes[(gModes.indexOf(cur)+1)%gModes.length];
      document.querySelector(`#gizmo-modes button[data-gz="${{nxt}}"]`)?.click();
      showToast('Gizmo: '+nxt.toUpperCase());
    }} else {{
      document.querySelector('#gizmo-modes button[data-gz="translate"]')?.click();
      showToast('Gizmo: Move');
    }}
  }}
  else if(e.key==='[' || e.key===']'){{
    const sel=document.querySelector('#clip-box select');
    if(sel && sel.options.length){{
      const n=sel.options.length, d=(e.key===']'?1:-1);
      sel.selectedIndex=(sel.selectedIndex+d+n)%n;
      sel.dispatchEvent(new Event('change'));
      showToast('Clip: '+sel.options[sel.selectedIndex].textContent);
    }}
  }}
  else if(e.key===' '){{e.preventDefault(); if(curAction){{curAction.paused=!curAction.paused; setStatus(curAction.paused?'Paused':'Playing'); showToast(curAction.paused?'Paused':'Playing');}}}}
}});
ctl.addEventListener('start',()=>{{camGoal=null;}});

const setStatus = (m)=>{{ document.getElementById('status').textContent = m; }};
document.querySelectorAll('.tabs button').forEach(btn=>btn.onclick=()=>{{
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  const t=btn.dataset.tab;
  ['body','face','hair','sculpt','layers'].forEach(k=>document.getElementById('tab-'+k).style.display=(k===t?'block':'none'));
}});

// Unified Top Tool Bar — ZERO conflicting modes!
let activeTool='orbit'; // orbit | hair | body | tear | fluid
function setTool(t) {{
  activeTool=t;
  ['orbit','hair','body','tear','fluid'].forEach(k=>document.getElementById('tb-'+k).className='');
  const cls={{orbit:'tool-on',hair:'tool-hair',body:'tool-body',tear:'tool-tear',fluid:'tool-fluid'}}[t];
  document.getElementById('tb-'+t).className=cls;
  document.getElementById('tb-hint').textContent={{
    orbit:'Drag to orbit · R reset · Space pause',
    hair:'Drag on hair to sculpt/freeze (Right-Drag orbits)',
    body:'Drag on body to sculpt (X symmetry)',
    tear:'Drag on any visible garment to rip/repair',
    fluid:'Drag on body or clothes to soak/slime/dry',
  }}[t];
  const rCol={{orbit:'rgba(94,234,212,.9)',hair:'rgba(167,139,250,.95)',body:'rgba(52,211,153,.95)',tear:'rgba(244,114,182,.95)',fluid:'rgba(56,189,248,.95)'}}[t];
  const ringEl=document.getElementById('ring'); if(ringEl) ringEl.style.borderColor=rCol;
}}
['orbit','hair','body','tear','fluid'].forEach(k=>document.getElementById('tb-'+k).onclick=()=>setTool(k));

const CUP_NAMES=['A','A+','B','C','D','DD','E','F','G'];
const pct=(v)=>`${{v>=0?'+':''}}${{Math.round(v*100)}}%`;
const cupFmt=(v)=>CUP_NAMES[Math.max(0,Math.min(CUP_NAMES.length-1,Math.round((v+1)*0.5*(CUP_NAMES.length-1))))]+` (${{v>=0?'+':''}}${{v.toFixed(1)}})`;
const cmFmt=(v)=>`${{Math.round(166+v*16)}} cm`;
// Balanced, distinct, non-contradictory silhouette presets (zero 200% bust/hip stacking!)
const BODY_PRESETS={{
  default:{{}},
  petite:{{height:-.55,build:-.40,bust:-.45,waist:-.30,hips:-.20,thighs:-.20}},
  slim_flat:{{build:-.72,bust:-.95,waist:-.45,hips:-.25,thighs:-.28}},
  athletic:{{muscle:.85,shoulders:.35,waist:-.45,hips:.18,glutes:.38,thighs:.42,bust:0}},
  slim_curvy:{{build:-.32,waist:-.68,bust:.52,bust_shape:.40,hips:.42,glutes:.45,thighs:.15}},
  hourglass:{{glam_hourglass:.65,waist:-.35,bust:.28,bust_shape:.35,hips:.20,glutes:.25}},
  bombshell:{{glam_hourglass:.78,waist:-.40,bust:.52,bust_shape:.10,hips:.32,glutes:.38,thighs:.22}},
  pear:{{shoulders:-.28,bust:-.12,waist:-.55,hips:.78,glutes:.72,thighs:.52}},
  voluptuous:{{build:.68,waist:.22,bust:.62,bust_shape:-.35,hips:.52,glutes:.52,thighs:.42}},
  tall_model:{{height:.72,build:-.48,waist:-.48,bust:.18,hips:.15,thighs:-.14}},
}};
const MALE_BODY_PRESETS={{
  default:{{}},
  lean:{{build:-.62,muscle:.20,waist:-.32,shoulders:-.12,bust:-.45,thighs:-.22}},
  athletic:{{muscle:.65,shoulders:.38,waist:-.22,bust:.32,bust_shape:.50,arms:.30,thighs:.28}},
  swimmer:{{height:.42,muscle:.55,shoulders:.68,waist:-.32,bust:.22,hips:-.20,thighs:.18}},
  v_taper:{{hero_v_taper:.75,shoulders:.32,bust:.18,arms:.22}},
  hero:{{hero_v_taper:.88,shoulders:.42,bust:.25,bust_shape:.20,arms:.38,thighs:.30}},
  muscular:{{muscle:.92,shoulders:.38,bust:.28,bust_shape:.25,arms:.48,thighs:.45,glutes:.25}},
  powerlifter:{{muscle:.80,build:.52,shoulders:.48,waist:.18,bust:.30,bust_shape:.20,arms:.55,thighs:.62}},
  brawler:{{height:-.18,muscle:.82,build:.32,shoulders:.40,bust:.25,arms:.52,thighs:.38}},
  heavy:{{build:.78,waist:.48,bust:.12,bust_shape:-.40,hips:.36,thighs:.48}},
  tall:{{height:.72,build:-.28,muscle:.38,shoulders:.32,waist:-.25}},
}};
const FACE_PRESETS={{default:{{}},sharp:{{face_width:-.3,jaw_width:-.45,chin_length:.35,cheekbones:.7,nose_size:-.15,nose_width:-.35,brow_height:-.2,eye_size:.15}},soft:{{face_width:.3,jaw_width:-.3,chin_length:-.35,cheekbones:.35,nose_size:-.3,brow_height:.25,eye_size:.65,lip_fullness:.6}},heroic:{{face_width:-.22,jaw_width:1.0,chin_length:.90,cheekbones:1.0,nose_size:-.05,nose_width:-.35,brow_height:-.78,eye_size:-.28,eye_spacing:.12,lip_fullness:.10}},elf:{{face_width:-.3,jaw_width:-.52,chin_length:.4,cheekbones:.75,nose_size:-.2,nose_width:-.4,brow_height:.35,eye_size:.8,eye_spacing:.35}},rugged:{{face_width:.58,jaw_width:.68,chin_length:.08,cheekbones:.08,nose_size:.78,nose_width:.80,brow_height:-.52,eye_size:-.18,eye_spacing:.28,lip_fullness:-.25}}}};
const HAIR_SWATCHES=[['#16161a','#2c2f3a'],['#3d2418','#6b3f28'],['#7c2d12','#d97706'],['#d4b46a','#f7e5b0'],['#9ca3af','#e5e7eb'],['#06b6d4','#a855f7'],['#be185d','#fda4af']];
const SUIT_SWATCHES=[['#111318',0.12,0.22],['#cc1f2c',0.22,0.12],['#06b6d4',0.18,0.40],['#f1f5f9',0.26,0.08],['#059669',0.24,0.28],['#eab308',0.22,0.75]];
// Match BOTH glTF node names ('Body','Bodysuit','Hair','BeardViking') AND raw mesh names ('base','heroine_suit_1','o4saken_long01','mhair02','moustacheviking','faun_beard','scruffy_beard')!
const isBodyName=(name)=>/^(body|base)$/i.test(name);
const isBeardName=(name)=>/beard|moust?ache|goatee|stache|facialhair/i.test(name);
const isHairName=(name)=>!isBeardName(name)&&/(^hair|mhair\\d*|hair_\\d+|hair_bun|short_messy|long01|braid|bob|animehair|junglebook|cortu_short|culturalibre_hair|rehmanpolanski_hair)/i.test(name);
const isGarment=(name)=>!(isBodyName(name)||isHairName(name)||isBeardName(name)||/(eye|brow|lash)/i.test(name));

let mixer=null, curAction=null, headCenter=new THREE.Vector3(0,1.48,0), chestBone=null, rootObj=null, heightVal=0;
const clock=new THREE.Clock();
let hairObjs=[], bodyObj=null, morphMeshes=[], layerMeshes=[], clothMap=new Map();
let chestVal=0.0, firmVal=0.6, physicsAmt=0.75;
let spX=0,spY=0,spZ=0, svX=0,svY=0,svZ=0, prevBPos=null, prevBVel=new THREE.Vector3(), shakeTimer=0.0;
const bodySliderMap={{}};

function setMorph(name,v){{morphMeshes.forEach(m=>{{const i=m.morphTargetDictionary[name]; if(i!==undefined) m.morphTargetInfluences[i]=v;}});}}
document.getElementById('s-phys').oninput=(e)=>{{physicsAmt=+e.target.value; document.getElementById('v-phys').textContent=Math.round(physicsAmt*100)+'%';}};
document.getElementById('btn-test-bounce').onclick=()=>{{svY-=11.5*Math.max(0.4,physicsAmt); svZ+=4.0; setStatus('Fired bounce impulse!');}};
document.getElementById('btn-test-shake').onclick=()=>{{shakeTimer=1.6; setStatus('Shaking torso!');}};

// Hair Color & Ombre
function recolorHairTextures(){{
  const rCol=new THREE.Color(document.getElementById('hc-root').value);
  const tCol=new THREE.Color(document.getElementById('hc-tip').value);
  const mixAmt=+document.getElementById('hc-mix').value, bright=+document.getElementById('hc-bright').value, op=+document.getElementById('hm-op').value;
  hairObjs.forEach(h=>{{
    const mat=h.mesh.material; if(!mat) return;
    mat.opacity=op;
    if(op<0.99){{mat.transparent=true; mat.depthWrite=false; mat.alphaTest=0.18;}}
    else{{mat.transparent=false; mat.depthWrite=true; mat.alphaTest=0.40;}}
    mat.side=THREE.DoubleSide;
    if(mixAmt<=0.01 && Math.abs(bright-1)<0.02 && h.origMap){{mat.map=h.origMap; mat.color.set(0xffffff); mat.needsUpdate=true; return;}}
    if(!h.origCanvas){{
      if(h.origMap && h.origMap.image && h.origMap.image.width>0){{
        const c=document.createElement('canvas'); c.width=Math.min(512,h.origMap.image.width); c.height=Math.min(512,h.origMap.image.height);
        const ctx=c.getContext('2d'); ctx.drawImage(h.origMap.image,0,0,c.width,c.height);
        h.origCanvas=c; h.origData=ctx.getImageData(0,0,c.width,c.height);
        h.workCanvas=document.createElement('canvas'); h.workCanvas.width=c.width; h.workCanvas.height=c.height;
        h.workTex=new THREE.CanvasTexture(h.workCanvas); h.workTex.flipY=h.origMap.flipY; h.workTex.colorSpace=THREE.SRGBColorSpace;
      }} else {{mat.color.copy(rCol).multiplyScalar(bright); mat.needsUpdate=true; return;}}
    }}
    const src=h.origData.data, w=h.origCanvas.width, hh=h.origCanvas.height;
    const wctx=h.workCanvas.getContext('2d'), dst=wctx.createImageData(w,hh), dd=dst.data;
    for(let y=0;y<hh;y++){{
      const vf=y/Math.max(1,hh-1), tr=rCol.r*(1-vf)+tCol.r*vf, tg=rCol.g*(1-vf)+tCol.g*vf, tb=rCol.b*(1-vf)+tCol.b*vf;
      for(let x=0;x<w;x++){{
        const i=(y*w+x)*4, or=src[i]/255, og=src[i+1]/255, ob=src[i+2]/255;
        const lum=Math.min(1.0, Math.pow(0.299*or+0.587*og+0.114*ob, 0.56)*1.6);
        dd[i]=Math.min(255,(or*(1-mixAmt)+tr*lum*mixAmt)*bright*255);
        dd[i+1]=Math.min(255,(og*(1-mixAmt)+tg*lum*mixAmt)*bright*255);
        dd[i+2]=Math.min(255,(ob*(1-mixAmt)+tb*lum*mixAmt)*bright*255);
        dd[i+3]=src[i+3];
      }}
    }}
    wctx.putImageData(dst,0,0); h.workTex.needsUpdate=true; mat.map=h.workTex; mat.color.set(0xffffff); mat.needsUpdate=true;
  }});
}}
const swBox=document.getElementById('hc-swatches');
HAIR_SWATCHES.forEach(([r,t])=>{{
  const b=document.createElement('button'); b.className='swatch'; b.style.background=`linear-gradient(135deg,${{r}},${{t}})`;
  b.onclick=()=>{{document.getElementById('hc-root').value=r; document.getElementById('hc-tip').value=t; document.getElementById('hc-mix').value='0.90'; document.getElementById('hc-bright').value='1.18'; recolorHairTextures();}};
  swBox.appendChild(b);
}});
['hc-root','hc-tip','hc-mix','hc-bright','hm-op'].forEach(id=>document.getElementById(id).oninput=recolorHairTextures);

// Head/Neck Collision Guard
function pushOutOfHead(wp){{
  const dy=wp.y-headCenter.y, dx=wp.x-headCenter.x, dz=wp.z-headCenter.z;
  const rx=0.098, ry=0.125, rz=0.112, n2=(dx/rx)**2+(dy/ry)**2+(dz/rz)**2;
  if(n2<1.0 && n2>1e-5){{const k=1.02/Math.sqrt(n2); wp.set(headCenter.x+dx*k, headCenter.y+dy*k, headCenter.z+dz*k);}}
  if(wp.y<headCenter.y-0.08 && wp.y>headCenter.y-0.42){{
    const nr=0.082+Math.max(0,(headCenter.y-0.14-wp.y)*0.22), d2=dx*dx+dz*dz;
    if(d2<nr*nr && d2>1e-6){{const s=nr/Math.sqrt(d2); wp.x=headCenter.x+dx*s; wp.z=headCenter.z+dz*s;}}
  }}
}}
function applyHairCombined(){{
  const vol=+document.getElementById('hm-vol').value, len=+document.getElementById('hm-len').value;
  const wid=+document.getElementById('hm-wid').value, drp=+document.getElementById('hm-drp').value;
  hairObjs.forEach(h=>{{
    const arr=h.mesh.geometry.attributes.position.array, base=h.sculptPos, fm=h.freezeMask;
    for(let i=0;i<base.length;i+=3){{
      const bx=base[i], by=base[i+1], bz=base[i+2], free=1-fm[i/3];
      const dropF=Math.max(0,Math.min(1,(h.maxY-by)/Math.max(0.08,h.maxY-h.minY))), w=dropF*free;
      arr[i]=bx+(bx-h.cx)*(vol*0.32+wid*0.38)*w; arr[i+1]=by-(len*0.22+drp*0.10)*w*dropF; arr[i+2]=bz+(bz-h.cz)*(vol*0.32)*w;
    }}
    h.mesh.geometry.attributes.position.needsUpdate=true; h.mesh.geometry.computeVertexNormals();
  }});
}}
['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).oninput=applyHairCombined);

// Unified Undo/Redo (Hair + Body sculpt!)
let undoStack=[], redoStack=[];
function pushUndo(){{
  const snap={{
    hair:hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})),
    body:bodyObj?new Float32Array(bodyObj.mesh.geometry.attributes.position.array):null,
  }};
  undoStack.push(snap); if(undoStack.length>15) undoStack.shift(); redoStack=[];
}}
function restoreSnap(s){{
  hairObjs.forEach((h,i)=>{{h.sculptPos.set(s.hair[i].p); h.freezeMask.set(s.hair[i].f);}});
  applyHairCombined();
  if(bodyObj && s.body){{bodyObj.mesh.geometry.attributes.position.array.set(s.body); bodyObj.mesh.geometry.attributes.position.needsUpdate=true; bodyObj.mesh.geometry.computeVertexNormals();}}
}}
document.getElementById('b-undo').onclick=()=>{{if(!undoStack.length)return; redoStack.push({{hair:hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})),body:bodyObj?new Float32Array(bodyObj.mesh.geometry.attributes.position.array):null}}); restoreSnap(undoStack.pop()); setStatus('Undo!');}};
document.getElementById('b-redo').onclick=()=>{{if(!redoStack.length)return; undoStack.push({{hair:hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})),body:bodyObj?new Float32Array(bodyObj.mesh.geometry.attributes.position.array):null}}); restoreSnap(redoStack.pop()); setStatus('Redo!');}};
document.getElementById('b-clear-freeze').onclick=()=>{{hairObjs.forEach(h=>h.freezeMask.fill(0)); setStatus('All hair unfrozen.');}};
document.getElementById('b-reset').onclick=()=>{{
  pushUndo();
  hairObjs.forEach(h=>{{h.sculptPos.set(h.origPos); h.freezeMask.fill(0);}});
  ['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).value='0');
  applyHairCombined();
  if(bodyObj){{bodyObj.mesh.geometry.attributes.position.array.set(bodyObj.origPos); bodyObj.mesh.geometry.attributes.position.needsUpdate=true; bodyObj.mesh.geometry.computeVertexNormals();}}
  setStatus('Reset Hair & Body sculpt.');
}};
document.getElementById('b-save').onclick=async()=>{{
  const payload={{name:'studio_v4_sculpt',hair_deltas:[],body_deltas:[]}};
  if(hairObjs.length){{const h=hairObjs[0], c=h.mesh.geometry.attributes.position.array, o=h.origPos; for(let i=0;i<c.length;i+=3){{const dx=c[i]-o[i],dy=c[i+1]-o[i+1],dz=c[i+2]-o[i+2]; if(dx*dx+dy*dy+dz*dz>1e-7) payload.hair_deltas.push([i/3,+dx.toFixed(5),+dy.toFixed(5),+dz.toFixed(5)]);}}}}
  if(bodyObj){{const c=bodyObj.mesh.geometry.attributes.position.array, o=bodyObj.origPos; for(let i=0;i<c.length;i+=3){{const dx=c[i]-o[i],dy=c[i+1]-o[i+1],dz=c[i+2]-o[i+2]; if(dx*dx+dy*dy+dz*dz>1e-7) payload.body_deltas.push([i/3,+dx.toFixed(5),+dy.toFixed(5),+dz.toFixed(5)]);}}}}
  const r=await fetch('/save-hair',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload)}});
  const j=await r.json(); setStatus(j.ok?('Saved '+j.path):('Error: '+j.error));
}};

// === Per-Garment Material, Color & TRUE Seamless Tileable Real-Life Fishnet / Lace Generator ===
function syncTearPreview(en){{
  const pv=document.getElementById('tear-prev'); if(!pv) return;
  const pctx=pv.getContext('2d'); pctx.fillStyle='#ffffff'; pctx.fillRect(0,0,84,84);
  if(en && en.compCanvas) pctx.drawImage(en.compCanvas,0,0,84,84);
  else if(en && en.patCanvas) pctx.drawImage(en.patCanvas,0,0,84,84);
  else if(en && en.tearCanvas) pctx.drawImage(en.tearCanvas,0,0,84,84);
}}
function ensureCompCanvas(en){{
  if(!en.compCanvas){{
    const c=document.createElement('canvas'); c.width=512; c.height=512;
    en.compCanvas=c;
    const tx=new THREE.CanvasTexture(c);
    tx.wrapS=tx.wrapT=THREE.RepeatWrapping; tx.flipY=false;
    tx.anisotropy=8; tx.generateMipmaps=true;
    en.compTex=tx;
  }}
}}
// Composites active TILED seamless pattern (fishnet/lace) x painted tear mask (ZERO reset when tearing OR switching Water/Gel/Chrome FX!)
function updateGarmentAlphaComposite(en){{
  const m=en.mesh.material || en.mat;
  en.mat=m;
  const pCut=+document.getElementById('pat-cut').value;
  const curFx=meshFxMap.get(en.mesh.name)||'normal';
  const isTransFx=(curFx==='water'||curFx==='gel'||curFx==='holo');
  const op=+document.getElementById('fx-op').value;
  const xray=document.getElementById('fx-xray').checked;
  const dw=isTransFx?((op>=0.98)||(!xray && op>=0.85)):true;
  if(!en.hasPattern && !en.hasPaintedTear){{
    m.alphaMap=en.origAlphaMap; m.alphaTest=en.origAlphaTest;
    if(!isTransFx){{m.transparent=false; m.depthWrite=true;}}
    m.needsUpdate=true;
    syncTearPreview(null);
    return;
  }}
  // Keep custom net/lace color synced across ALL finishes/FX!
  if(en.hasPattern && document.getElementById('pat-col-on').checked){{
    m.color.copy(new THREE.Color(document.getElementById('pat-col').value));
    m.map=null;
  }}
  if(en.hasPattern && !en.hasPaintedTear){{
    en.patTex.needsUpdate=true;
    const needC=(m.alphaMap!==en.patTex);
    m.alphaMap=en.patTex; m.alphaTest=pCut; m.transparent=isTransFx && op<0.99; m.depthWrite=dw; m.side=THREE.DoubleSide;
    if(needC) m.needsUpdate=true;
    syncTearPreview(en);
    return;
  }}
  if(!en.hasPattern && en.hasPaintedTear){{
    en.tearTex.needsUpdate=true;
    const needC=(m.alphaMap!==en.tearTex);
    m.alphaMap=en.tearTex; m.alphaTest=pCut; m.transparent=isTransFx && op<0.99; m.depthWrite=dw; m.side=THREE.DoubleSide;
    if(needC) m.needsUpdate=true;
    syncTearPreview(en);
    return;
  }}
  // BOTH pattern AND painted tears active -> multiply tiled pattern with tear mask into compCanvas (ZERO wipe!)
  ensureCompCanvas(en);
  const cc=en.compCanvas.getContext('2d'), W=512, H=512;
  cc.globalCompositeOperation='source-over';
  cc.fillStyle='#000000'; cc.fillRect(0,0,W,H);
  const sx=Math.max(1,en.patRepeatX||12), sy=Math.max(1,en.patRepeatY||12);
  const ox=(en.patOffsetX||0), oy=(en.patOffsetY||0), rot=(en.patRot||0)*Math.PI/180;
  // Tile pattern cleanly into UV space using an offscreen repeating pattern!
  cc.save();
  cc.translate(W/2,H/2); cc.rotate(rot); cc.translate(-W/2,-H/2);
  const patObj=cc.createPattern(en.patCanvas,'repeat');
  if(patObj){{
    cc.save();
    cc.translate((ox*W), (oy*H));
    cc.scale(1/sx, 1/sy);
    cc.fillStyle=patObj;
    cc.fillRect(-W*sx, -H*sy, W*sx*3, H*sy*3);
    cc.restore();
  }}
  cc.restore();
  // Multiply by painted tear mask so black rips punch straight through the active fishnet/lace!
  cc.globalCompositeOperation='multiply';
  if(en.tearCanvas) cc.drawImage(en.tearCanvas, 0, 0, W, H);
  cc.globalCompositeOperation='source-over';
  en.compTex.needsUpdate=true;
  const needC=(m.alphaMap!==en.compTex);
  m.alphaMap=en.compTex; m.alphaTest=pCut; m.transparent=isTransFx && op<0.99; m.depthWrite=dw; m.side=THREE.DoubleSide;
  if(needC) m.needsUpdate=true;
  syncTearPreview(en);
}}
function ensurePatCanvas(en){{
  if(!en.patCanvas){{
    const c=document.createElement('canvas'); c.width=512; c.height=512;
    en.patCanvas=c;
    const tx=new THREE.CanvasTexture(c);
    tx.wrapS=tx.wrapT=THREE.RepeatWrapping; tx.flipY=false;
    tx.anisotropy=8; tx.generateMipmaps=true;
    en.patTex=tx;
  }}
}}
// Draws a SINGLE 100% SEAMLESS TILE (512x512) of continuous woven cords; GPU tex.repeat packs ANY density!
function drawCutoutPattern(ctx, pat, lwFrac, openness, invert){{
  const W=512, H=512;
  const bg=invert?'#ffffff':'#000000'; // black = cutout hole, white = solid woven cord
  const fg=invert?'#000000':'#ffffff';
  const cord=Math.max(4, Math.round(W * lwFrac * 0.28));
  ctx.fillStyle=bg; ctx.fillRect(0,0,W,H);
  ctx.strokeStyle=fg; ctx.fillStyle=fg; ctx.lineCap='round'; ctx.lineJoin='round';
  if(pat==='fishnet'){{
    // Real woven diagonal diamond fishnet (continuous intersecting threads — wraps seamlessly edge-to-edge!)
    ctx.lineWidth=cord;
    ctx.beginPath();
    for(let k=-2;k<=2;k++){{
      ctx.moveTo(k*W/2, 0); ctx.lineTo(k*W/2+W, H);
      ctx.moveTo(k*W/2, H); ctx.lineTo(k*W/2+W, 0);
    }}
    ctx.stroke();
    // Subtle woven knot thickenings at intersections just like real fishnet tights!
    const kr=cord*0.72;
    for(const kx of [0,W/2,W]) for(const ky of [0,H/2,H]){{ctx.beginPath(); ctx.arc(kx,ky,kr,0,Math.PI*2); ctx.fill();}}
    ctx.beginPath(); ctx.arc(W/4,H/4,kr,0,Math.PI*2); ctx.arc(3*W/4,H/4,kr,0,Math.PI*2);
    ctx.arc(W/4,3*H/4,kr,0,Math.PI*2); ctx.arc(3*W/4,3*H/4,kr,0,Math.PI*2); ctx.fill();
  }} else if(pat==='hexnet'){{
    ctx.lineWidth=cord;
    const drawHex=(cx,cy,r)=>{{ctx.beginPath(); for(let k=0;k<6;k++){{const a=k*Math.PI/3; const px=cx+Math.cos(a)*r, py=cy+Math.sin(a)*r; if(k===0)ctx.moveTo(px,py); else ctx.lineTo(px,py);}} ctx.closePath(); ctx.stroke();}};
    const r=W/3.0;
    for(const [cx,cy] of [[0,0],[W,0],[0,H],[W,H],[W/2,H/2],[W/2,0],[W/2,H],[0,H/2],[W,H/2]]) drawHex(cx,cy,r);
  }} else if(pat==='lace_floral'){{
    // Intricately woven French lace: outer scallop rings + diamond backing + rosette petals!
    ctx.lineWidth=Math.max(4, cord*0.55);
    ctx.beginPath();
    ctx.moveTo(0,0); ctx.lineTo(W,H); ctx.moveTo(0,H); ctx.lineTo(W,0);
    ctx.moveTo(W/2,0); ctx.lineTo(W,H/2); ctx.lineTo(W/2,H); ctx.lineTo(0,H/2); ctx.closePath(); ctx.stroke();
    ctx.lineWidth=Math.max(5, cord*0.85);
    const drawRosette=(cx,cy)=>{{
      ctx.beginPath(); ctx.arc(cx,cy,W*0.18,0,Math.PI*2); ctx.stroke();
      for(let k=0;k<6;k++){{const a=k*Math.PI/3; ctx.beginPath(); ctx.arc(cx+Math.cos(a)*W*0.12,cy+Math.sin(a)*W*0.12,W*0.075,0,Math.PI*2); ctx.stroke();}}
      ctx.beginPath(); ctx.arc(cx,cy,W*0.045,0,Math.PI*2); ctx.fill();
    }};
    drawRosette(W/2,H/2); drawRosette(0,0); drawRosette(W,0); drawRosette(0,H); drawRosette(W,H);
  }} else if(pat==='lace_eyelet'){{
    ctx.fillStyle=fg; ctx.fillRect(0,0,W,H);
    ctx.fillStyle=bg;
    const r=W*0.30*Math.max(0.25,openness);
    for(const [cx,cy] of [[W/4,H/4],[3*W/4,3*H/4]]){{ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.fill();}}
    for(const [cx,cy] of [[3*W/4,H/4],[W/4,3*H/4]]){{ctx.beginPath(); ctx.arc(cx,cy,r*0.55,0,Math.PI*2); ctx.fill();}}
  }} else if(pat==='grid'){{
    ctx.lineWidth=cord*1.2;
    ctx.beginPath();
    for(const p of [0,W/2,W]){{ctx.moveTo(p,0); ctx.lineTo(p,H); ctx.moveTo(0,p); ctx.lineTo(W,p);}}
    ctx.stroke();
  }} else if(pat==='stripes'){{
    ctx.fillRect(0,0,Math.max(8,cord*1.8),H);
    ctx.fillRect(W/2,0,Math.max(8,cord*1.8),H);
    ctx.lineWidth=Math.max(3,cord*0.35);
    ctx.beginPath(); ctx.moveTo(W/4,0); ctx.lineTo(W/4,H); ctx.moveTo(3*W/4,0); ctx.lineTo(3*W/4,H); ctx.stroke();
  }} else if(pat==='hearts'){{
    ctx.fillStyle=fg; ctx.fillRect(0,0,W,H);
    ctx.fillStyle=bg;
    const hs=W*0.24*Math.max(0.3,openness);
    const drawH=(cx,cy)=>{{ctx.beginPath(); ctx.moveTo(cx,cy+hs*0.85); ctx.bezierCurveTo(cx-hs*1.4,cy-hs*0.15,cx-hs*0.8,cy-hs*1.2,cx,cy-hs*0.35); ctx.bezierCurveTo(cx+hs*0.8,cy-hs*1.2,cx+hs*1.4,cy-hs*0.15,cx,cy+hs*0.85); ctx.fill();}};
    drawH(W/2,H/2); drawH(0,0); drawH(W,0); drawH(0,H); drawH(W,H);
  }} else if(pat==='chevron'){{
    ctx.lineWidth=cord;
    ctx.beginPath();
    for(let y=0;y<=H;y+=H/2){{ctx.moveTo(0,y); ctx.lineTo(W/2,y+H/4); ctx.lineTo(W,y);}}
    ctx.stroke();
  }}
}}
function applyGarmentStyle() {{
  const en=clothMap.get(document.getElementById('fab-target').value); if(!en) return;
  const col=new THREE.Color(document.getElementById('fab-col').value);
  const mix=+document.getElementById('fab-tint').value;
  const pat=document.getElementById('pat-sel').value;
  const sx=+document.getElementById('pat-sx').value, sy=+document.getElementById('pat-sy').value;
  const ox=+document.getElementById('pat-ox').value, oy=+document.getElementById('pat-oy').value;
  const rot=+document.getElementById('pat-rot').value, lw=+document.getElementById('pat-lw').value;
  const pOpen=+document.getElementById('pat-open').value, pCut=+document.getElementById('pat-cut').value;
  const pInv=document.getElementById('pat-inv').checked;
  const rough=+document.getElementById('fab-rough').value, metal=+document.getElementById('fab-metal').value;
  const thickM=(+document.getElementById('fab-thick').value)*0.001;
  const m=en.mat;
  m.roughness=rough; m.metalness=metal;
  if(mix>0.01) {{ m.color.lerpColors(new THREE.Color(0xffffff), col, mix); if(mix>0.65 && en.origMap) m.map=null; }}
  else {{ m.color.set(0xffffff); if(en.origMap) m.map=en.origMap; }}
  const patColOn=document.getElementById('pat-col-on').checked;
  if(pat!=='none' && patColOn){{
    const pc=new THREE.Color(document.getElementById('pat-col').value);
    m.color.copy(pc); m.map=null;
  }}
  // Live garment Fabric Thickness (mm) along original normals relative to origPos (keeps single-wall & tearable!)
  if(en.mesh.userData.origPos && en.mesh.userData.origNrm && Math.abs((en.lastThick||0)-thickM)>1e-5){{
    en.lastThick=thickM;
    const pa=en.mesh.geometry.attributes.position, arr=pa.array, op=en.mesh.userData.origPos, on=en.mesh.userData.origNrm;
    for(let i=0;i<arr.length;i+=3){{arr[i]=op[i]+on[i]*thickM; arr[i+1]=op[i+1]+on[i+1]*thickM; arr[i+2]=op[i+2]+on[i+2]*thickM;}}
    pa.needsUpdate=true; en.mesh.geometry.computeVertexNormals();
  }}
  if(pat!=='none'){{
    en.hasPattern=true; en.patRepeatX=sx; en.patRepeatY=sy; en.patOffsetX=ox; en.patOffsetY=oy; en.patRot=rot;
    ensurePatCanvas(en);
    drawCutoutPattern(en.patCanvas.getContext('2d'), pat, lw, pOpen, pInv);
    en.patTex.repeat.set(sx, sy);
    en.patTex.offset.set(ox, oy);
    en.patTex.center.set(0.5, 0.5);
    en.patTex.rotation=rot*Math.PI/180;
    en.patTex.needsUpdate=true;
  }} else {{
    en.hasPattern=false;
  }}
  updateGarmentAlphaComposite(en);
  if(window.__recordGarmentStyle) window.__recordGarmentStyle(en.mesh.name, meshFxMap.get(en.mesh.name)||'normal');
}}
const PAT_PRESETS={{
  micro:{{pat:'fishnet',sx:36,sy:36,lw:0.14,rot:0,open:0.65}},
  classic:{{pat:'fishnet',sx:18,sy:18,lw:0.20,rot:0,open:0.60}},
  jumbo:{{pat:'fishnet',sx:7,sy:7,lw:0.26,rot:0,open:0.55}},
  hex:{{pat:'hexnet',sx:16,sy:16,lw:0.18,rot:0,open:0.58}},
  flace:{{pat:'lace_floral',sx:10,sy:10,lw:0.28,rot:0,open:0.52}},
  pinstripe:{{pat:'stripes',sx:22,sy:4,lw:0.20,rot:0,open:0.50}},
}};
document.querySelectorAll('#pat-presets button').forEach(b=>b.onclick=()=>{{
  const pp=PAT_PRESETS[b.dataset.pp]; if(!pp) return;
  document.getElementById('pat-sel').value=pp.pat;
  document.getElementById('pat-sx').value=pp.sx; document.getElementById('pat-sy').value=pp.sy;
  document.getElementById('pat-lw').value=pp.lw; document.getElementById('pat-rot').value=pp.rot;
  document.getElementById('pat-open').value=pp.open; document.getElementById('pat-inv').checked=false;
  applyGarmentStyle(); setStatus('Pattern preset: '+b.textContent);
}});
document.getElementById('fab-sel').onchange=(e)=>{{
  const val=e.target.value;
  if(['water','gel','wet','chrome','holo'].includes(val)){{
    applyCharacterFX(val);
    return;
  }}
  const p={{original:[.45,.08],latex:[.10,.25],silk:[.20,.14],vinyl:[.12,.38],leather:[.40,.08],linen:[.92,.0]}}[val];
  if(p){{document.getElementById('fab-rough').value=p[0]; document.getElementById('fab-metal').value=p[1];}}
  const tgt=document.getElementById('fab-target').value;
  if(tgt && meshFxMap.get(tgt) && meshFxMap.get(tgt)!=='normal') applyCharacterFX('normal');
  applyGarmentStyle();
}};
['fab-col','fab-tint','fab-rough','fab-metal','fab-thick','pat-col-on','pat-col','pat-sel','pat-sx','pat-sy','pat-ox','pat-oy','pat-rot','pat-lw','pat-open','pat-cut','pat-inv'].forEach(id=>{{
  const el=document.getElementById(id); if(el) el.addEventListener(el.type==='checkbox'||el.tagName==='SELECT'?'change':'input', ()=>{{
    if(id==='fab-col' || id==='fab-rough' || id==='fab-metal'){{
      const tgt=document.getElementById('fab-target').value;
      const cur=(tgt==='__all__')?fxMode:(meshFxMap.get(tgt)||'normal');
      if(cur!=='normal'){{applyCharacterFX(cur); return;}}
    }}
    applyGarmentStyle();
  }});
}});
let selectGarmentFn=()=>{{}};
document.getElementById('fab-target').onchange=(e)=>selectGarmentFn(e.target.value, true);
const fSw=document.getElementById('fab-swatches');
SUIT_SWATCHES.forEach(([c,r,me])=>{{
  const b=document.createElement('button'); b.className='swatch'; b.style.background=c;
  b.onclick=()=>{{document.getElementById('fab-col').value=c; document.getElementById('fab-tint').value='0.95'; document.getElementById('fab-rough').value=r; document.getElementById('fab-metal').value=me; applyGarmentStyle(); setStatus('Applied finish '+c+' to '+document.getElementById('fab-target').value);}};
  fSw.appendChild(b);
}});

// Paintable UV Tear / Damage Brush (Rip, Slash, Hole, Ladder Run, Repair!)
let tearStyle='rip';
document.querySelectorAll('#tear-styles button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#tear-styles button').forEach(x=>x.classList.remove('active-b'));
  b.classList.add('active-b'); tearStyle=b.dataset.ts; setTool('tear');
}});
function ensureTearCanvas(en){{
  if(!en.tearCanvas){{
    const c=document.createElement('canvas'); c.width=256; c.height=256;
    const ctx=c.getContext('2d'); ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,256,256);
    en.tearCanvas=c; en.tearTex=new THREE.CanvasTexture(c); en.tearTex.flipY=false; en.tearTex.wrapS=en.tearTex.wrapT=THREE.RepeatWrapping;
  }}
}}
function paintTearUV(en, uv){{
  ensureTearCanvas(en); en.hasPaintedTear=true;
  const ctx=en.tearCanvas.getContext('2d'), cx=uv.x*256, cy=uv.y*256, sz=+document.getElementById('ts-size').value;
  ctx.fillStyle=(tearStyle==='repair'?'#ffffff':'#000000');
  if(tearStyle==='slash'){{ctx.save(); ctx.translate(cx,cy); ctx.rotate(0.4+Math.random()*0.4); ctx.fillRect(-sz*1.4,-3,sz*2.8,6); ctx.restore();}}
  else if(tearStyle==='ladder'){{for(let y=-sz*1.5;y<=sz*1.5;y+=4) ctx.fillRect(cx-sz*0.5, cy+y, sz, 2.2);}}
  else if(tearStyle==='hole' || tearStyle==='repair'){{ctx.beginPath(); ctx.arc(cx,cy,sz*0.9,0,Math.PI*2); ctx.fill();}}
  else {{for(let k=0;k<6;k++){{ctx.beginPath(); ctx.ellipse(cx+(Math.random()-0.5)*sz, cy+(Math.random()-0.5)*sz, sz*(0.38+Math.random()*0.55), sz*(0.18+Math.random()*0.28), Math.random()*3.14, 0, Math.PI*2); ctx.fill();}}}}
  en.tearTex.needsUpdate=true;
  // Non-destructive composite: active fishnet / lace stays intact underneath painted tears!
  updateGarmentAlphaComposite(en);
  if(window.__recordGarmentStyle) window.__recordGarmentStyle(en.mesh.name, meshFxMap.get(en.mesh.name)||'normal');
}}
document.getElementById('btn-test-rip').onclick=()=>{{
  const en=clothMap.get(document.getElementById('fab-target').value); if(!en) return;
  paintTearUV(en, new THREE.Vector2(0.50, 0.50));
  paintTearUV(en, new THREE.Vector2(0.32, 0.55));
  paintTearUV(en, new THREE.Vector2(0.68, 0.45));
  setStatus('Punched test rips on '+en.mesh.name+'!');
}};
document.getElementById('btn-clear-tear').onclick=()=>{{const en=clothMap.get(document.getElementById('fab-target').value); if(!en)return; en.hasPaintedTear=false; if(en.tearCanvas){{const ctx=en.tearCanvas.getContext('2d'); ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,256,256); en.tearTex.needsUpdate=true;}} applyGarmentStyle(); syncTearPreview(null); setStatus('Cleared tears.');}};
document.getElementById('btn-save-tear').onclick=()=>{{const en=clothMap.get(document.getElementById('fab-target').value); if(!en||!en.tearCanvas)return; const a=document.createElement('a'); a.download=en.mesh.name+'_tear.png'; a.href=en.tearCanvas.toDataURL(); a.click(); setStatus('Downloaded tear mask PNG.');}};

// === Fluid / Soak Brushes (pick ONE brush mode; capped natural wetness, never turns pitch black!) ===
let fluidStyle='water', fxMode='normal';
const FL_HINTS={{
  water:'Active brush: Soak — wet sheen + max 30% darken (never black)',
  sweat:'Active brush: Sweat — glistening droplet gloss spots',
  slime:'Active brush: Slime — glossy colored slime coat (uses Surface Color)',
  dry:'Active brush: Dry — erases wetness & slime back to dry original',
}};
const wetMap=new Map(); // mesh.name -> {{mesh, origMat, origRough, origCol, wetCanvas, wetTex, roughCanvas, roughTex, hasWet, wetAmt}}
document.querySelectorAll('#fluid-styles button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#fluid-styles button').forEach(x=>x.classList.remove('active-b'));
  b.classList.add('active-b'); fluidStyle=b.dataset.fl;
  const h=document.getElementById('fl-hint'); if(h) h.textContent=FL_HINTS[fluidStyle]||'';
  setTool('fluid');
}});
function ensureWetEntry(mesh){{
  let w=wetMap.get(mesh.name);
  if(w && w.wetCanvas) return w;
  const wc=document.createElement('canvas'); wc.width=256; wc.height=256;
  const wctx=wc.getContext('2d'); wctx.fillStyle='#ffffff'; wctx.fillRect(0,0,256,256);
  const rc2=document.createElement('canvas'); rc2.width=256; rc2.height=256;
  const rctx=rc2.getContext('2d'); const baseR=Math.round((mesh.material.roughness||0.5)*255);
  rctx.fillStyle=`rgb(${{baseR}},${{baseR}},${{baseR}})`; rctx.fillRect(0,0,256,256);
  const wt=new THREE.CanvasTexture(wc); wt.flipY=false; wt.wrapS=wt.wrapT=THREE.RepeatWrapping; wt.colorSpace=THREE.SRGBColorSpace;
  const rt=new THREE.CanvasTexture(rc2); rt.flipY=false; rt.wrapS=rt.wrapT=THREE.RepeatWrapping;
  w={{mesh, origMat:mesh.material, origRough:mesh.material.roughness, origCol:mesh.material.color.clone(), origMap:mesh.material.map, wetCanvas:wc, wetTex:wt, roughCanvas:rc2, roughTex:rt, hasWet:false, wetAmt:0.0, baseR}};
  wetMap.set(mesh.name, w);
  return w;
}}
function applyWetVisuals(w){{
  if(fxMode!=='normal') return;
  const m=w.mesh.material;
  m.roughnessMap=w.roughTex; m.roughness=1.0;
  w.roughTex.needsUpdate=true; w.wetTex.needsUpdate=true;
  if(w.origMap && !w.origMap.isCanvasTexture) m.map=w.origMap;
  m.emissiveMap=w.wetTex;
  if(w.hasWet) {{ m.emissive=new THREE.Color(0x000000); }}
  m.needsUpdate=true;
}}
function paintFluidUV(mesh, uv){{
  const w=ensureWetEntry(mesh); w.hasWet=true;
  const rctx=w.roughCanvas.getContext('2d'), wctx=w.wetCanvas.getContext('2d');
  const cx=uv.x*256, cy=uv.y*256, sz=+document.getElementById('fl-size').value, amt=+document.getElementById('fl-amt').value;
  if(fluidStyle==='dry'){{
    rctx.fillStyle=`rgb(${{w.baseR}},${{w.baseR}},${{w.baseR}})`;
    rctx.beginPath(); rctx.arc(cx,cy,sz,0,Math.PI*2); rctx.fill();
    w.wetAmt=Math.max(0.0, w.wetAmt - 0.14);
    mesh.material.color.copy(w.origCol).multiplyScalar(1.0 - 0.30*w.wetAmt);
    if(w.wetAmt<0.02){{mesh.material.color.copy(w.origCol); mesh.material.roughnessMap=null; mesh.material.roughness=w.origRough; w.hasWet=false;}}
  }} else if(fluidStyle==='sweat'){{
    for(let k=0;k<8;k++){{
      const dx=(Math.random()-0.5)*sz*1.6, dy=(Math.random()-0.5)*sz*1.6, rr=1.5+Math.random()*3.0;
      const g=Math.round((1-amt*0.9)*40);
      rctx.fillStyle=`rgb(${{g}},${{g}},${{g}})`; rctx.beginPath(); rctx.arc(cx+dx,cy+dy,rr,0,Math.PI*2); rctx.fill();
    }}
  }} else if(fluidStyle==='slime'){{
    const col=document.getElementById('fab-col').value;
    rctx.fillStyle='rgb(16,16,16)'; rctx.beginPath(); rctx.arc(cx,cy,sz,0,Math.PI*2); rctx.fill();
    wctx.fillStyle=col; wctx.globalAlpha=amt*0.65; wctx.beginPath(); wctx.arc(cx,cy,sz,0,Math.PI*2); wctx.fill(); wctx.globalAlpha=1.0;
    mesh.material.color.lerp(new THREE.Color(col), 0.08*amt);
  }} else {{
    // Water Soak: capped natural darkening (max 30% darker relative to origCol — NEVER turns black!)
    const g=Math.round(Math.max(18, 255*(1-amt*0.88)));
    rctx.fillStyle=`rgba(${{g}},${{g}},${{g}},${{amt*0.55}})`;
    rctx.beginPath(); rctx.arc(cx,cy,sz,0,Math.PI*2); rctx.fill();
    if(isGarment(mesh.name) || isHairName(mesh.name)){{
      w.wetAmt=Math.min(1.0, w.wetAmt + 0.05*amt);
      const maxDark=isHairName(mesh.name)?0.38:0.30;
      mesh.material.color.copy(w.origCol).multiplyScalar(1.0 - maxDark*w.wetAmt);
    }}
  }}
  applyWetVisuals(w);
}}
function getAllEditableMeshes(){{
  const seen=new Set(layerMeshes);
  const out=layerMeshes.slice();
  clothMap.forEach(en=>{{if(en && en.mesh && !seen.has(en.mesh)){{seen.add(en.mesh); out.push(en.mesh);}}}});
  return out;
}}
document.getElementById('btn-soak-all').onclick=()=>{{
  const tgt=document.getElementById('fab-target').value;
  const allM=getAllEditableMeshes();
  const targets=(tgt==='__all__')?allM.filter(m=>m.visible):allM.filter(m=>m.name===tgt);
  targets.forEach(m=>{{
    const w=ensureWetEntry(m); w.hasWet=true; w.wetAmt=1.0;
    const rctx=w.roughCanvas.getContext('2d'); rctx.fillStyle='rgb(20,20,20)'; rctx.fillRect(0,0,256,256);
    if(isGarment(m.name) || clothMap.has(m.name) || isHairName(m.name)) m.material.color.copy(w.origCol).multiplyScalar(isHairName(m.name)?0.62:0.70);
    m.material.roughness=1.0; m.material.roughnessMap=w.roughTex; m.material.metalness=Math.max(m.material.metalness||0,isHairName(m.name)?0.20:0.12);
    w.roughTex.needsUpdate=true; m.material.needsUpdate=true;
    if(isHairName(m.name)){{const hEl=document.getElementById('hm-drp'); if(hEl){{hEl.value=String(Math.min(1.0, (+hEl.value)+0.35)); applyHairCombined();}}}}
  }});
  setStatus('Soaked '+(tgt==='__all__'?'visible outfit & skin!':tgt+'!'));
}};
document.getElementById('btn-dry-all').onclick=()=>{{
  getAllEditableMeshes().forEach(m=>{{
    const w=wetMap.get(m.name);
    if(w){{w.hasWet=false; w.wetAmt=0.0; m.material.roughnessMap=null; m.material.roughness=w.origRough; m.material.color.copy(w.origCol); m.material.needsUpdate=true;}}
  }});
  applyGarmentStyle();
  setStatus('Dried all surfaces.');
}};

const meshFxMap=new Map(); // per-mesh FX mode ('normal'|'water'|'gel'|'wet'|'chrome'|'holo')
const FX_SWATCHES=[['#7dd3fc',0.42,'water'],['#22d3ee',0.58,'gel'],['#84cc16',0.64,'gel'],['#f472b6',0.56,'gel'],['#f59e0b',0.62,'gel'],['#111827',0.82,'gel']];
const fxSw=document.getElementById('fx-swatches');
if(fxSw) FX_SWATCHES.forEach(([c,op,mName])=>{{
  const b=document.createElement('button'); b.className='swatch'; b.style.background=c; b.title=mName+' '+c;
  b.onclick=()=>{{document.getElementById('fab-col').value=c; document.getElementById('fx-op').value=op; applyCharacterFX(mName);}};
  fxSw.appendChild(b);
}});
function applyCharacterFX(mode){{
  fxMode=mode;
  const tgt=document.getElementById('fab-target').value;
  const allM=getAllEditableMeshes();
  const targets=(tgt==='__all__')?allM:allM.filter(m=>m.name===tgt);
  document.querySelectorAll('#fx-modes button').forEach(b=>b.classList.toggle('out-on', b.dataset.fx===mode));
  const fxCol=new THREE.Color(document.getElementById('fab-col').value);
  const op=+document.getElementById('fx-op').value, rg=+document.getElementById('fab-rough').value;
  const cc=+document.getElementById('fx-coat').value, mt=+document.getElementById('fab-metal').value;
  const gl=+document.getElementById('fx-glow').value;
  const xray=document.getElementById('fx-xray').checked;
  const dw=(op>=0.98)||(!xray && op>=0.85);
  targets.forEach(m=>{{
    if(!m.userData.origMat) m.userData.origMat=m.material;
    const prevAlphaMap=m.material.alphaMap||null;
    const prevAlphaTest=m.material.alphaTest||0;
    meshFxMap.set(m.name, mode);
    if(mode==='normal'){{
      m.material=m.userData.origMat;
      m.material.needsUpdate=true;
    }} else if(mode==='water'){{
      m.material=new THREE.MeshPhysicalMaterial({{color:fxCol.clone().lerp(new THREE.Color(0xcffafe),0.45),roughness:rg,metalness:mt,transparent:op<0.99,opacity:op,reflectivity:1.0,clearcoat:cc,clearcoatRoughness:0.02,depthWrite:dw,alphaMap:prevAlphaMap,alphaTest:prevAlphaTest,side:THREE.DoubleSide}});
    }} else if(mode==='gel'){{
      m.material=new THREE.MeshPhysicalMaterial({{color:fxCol,roughness:rg,metalness:mt,transparent:op<0.99,opacity:op,emissive:fxCol.clone().multiplyScalar(gl),clearcoat:cc,clearcoatRoughness:0.03,depthWrite:dw,alphaMap:prevAlphaMap,alphaTest:prevAlphaTest,side:THREE.DoubleSide}});
    }} else if(mode==='wet'){{
      const wm=m.userData.origMat.clone();
      wm.roughness=Math.min(0.18,rg+0.03); wm.metalness=Math.max(wm.metalness||0,mt);
      if(isGarment(m.name)) wm.color.multiplyScalar(0.72);
      wm.alphaMap=prevAlphaMap; wm.alphaTest=prevAlphaTest;
      m.material=wm;
    }} else if(mode==='chrome'){{
      m.material=new THREE.MeshStandardMaterial({{color:fxCol.clone().lerp(new THREE.Color(0xffffff),0.65),metalness:Math.max(0.85,mt),roughness:Math.max(0.03,rg),alphaMap:prevAlphaMap,alphaTest:prevAlphaTest,side:THREE.DoubleSide}});
    }} else if(mode==='holo'){{
      m.material=new THREE.MeshBasicMaterial({{color:fxCol,wireframe:true,transparent:true,opacity:Math.max(0.20,op),depthWrite:false,alphaMap:prevAlphaMap,alphaTest:prevAlphaTest,side:THREE.DoubleSide}});
    }}
    // Re-sync garment entry + active pattern x tear mask directly onto the NEW FX material!
    const gEn=clothMap.get(m.name);
    if(gEn){{
      gEn.mat=m.material;
      if(gEn.hasPattern && document.getElementById('pat-col-on').checked){{
        m.material.color.copy(new THREE.Color(document.getElementById('pat-col').value));
        m.material.map=null;
      }}
      if(gEn.hasPattern || gEn.hasPaintedTear) updateGarmentAlphaComposite(gEn);
    }}
  }});
  const anyAnim=Array.from(meshFxMap.values()).some(v=>v==='gel'||v==='water');
  if(!anyAnim && rootObj){{const s=1+0.1*heightVal; rootObj.scale.set(s,s,s);}}
  if(window.__recordGarmentStyle) targets.forEach(m=>{{if(clothMap.has(m.name)) window.__recordGarmentStyle(m.name, mode);}});
  setStatus('FX '+mode+' (alpha '+Math.round(op*100)+'%) -> '+(tgt==='__all__'?'Whole Character':tgt));
}}
document.querySelectorAll('#fx-modes button').forEach(b=>b.onclick=()=>applyCharacterFX(b.dataset.fx));
['fx-op','fx-coat','fx-glow','fx-xray'].forEach(id=>{{
  const el=document.getElementById(id); if(el) el.addEventListener(el.type==='checkbox'?'change':'input',()=>{{if(fxMode!=='normal') applyCharacterFX(fxMode);}});
}});

// Brush State & Unified Tool Drag Handler (Hair, Body w/ X Symmetry + Clothes Follow, Garment Tear, Fluids!)
let hairBrush='comb', bodyBrush='inflate', brushing=false, lastHit=null;
document.querySelectorAll('#hair-brushes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#hair-brushes button').forEach(x=>x.classList.remove('active-b'));
  b.classList.add('active-b'); hairBrush=b.dataset.hb; setTool('hair');
}});
document.querySelectorAll('#body-brushes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#body-brushes button').forEach(x=>x.classList.remove('active-b'));
  b.classList.add('active-b'); bodyBrush=b.dataset.bb; setTool('body');
}});

const ring=document.getElementById('ring'), rc=new THREE.Raycaster(), ptr=new THREE.Vector2(), dPlane=new THREE.Plane(), tmpW=new THREE.Vector3(), tmpN=new THREE.Vector3();
function ptrRay(ev){{const rect=renderer.domElement.getBoundingClientRect(); ptr.x=((ev.clientX-rect.left)/rect.width)*2-1; ptr.y=-((ev.clientY-rect.top)/rect.height)*2+1; rc.setFromCamera(ptr,cam);}}
renderer.domElement.addEventListener('pointerdown', ev=>{{
  if(activeTool==='orbit' || ev.button===2 || ev.altKey) return;
  ptrRay(ev);
  if(activeTool==='tear'){{
    const visGarments=Array.from(clothMap.values()).filter(c=>c.mesh.visible).map(c=>c.mesh);
    const hits=rc.intersectObjects(visGarments,false);
    if(hits.length && hits[0].uv){{
      brushing=true; ctl.enabled=false;
      const en=clothMap.get(hits[0].object.name);
      if(en){{selectGarmentFn(en.mesh.name, false); paintTearUV(en, hits[0].uv); setStatus(`Tore ${{en.mesh.name}} @ UV (${{hits[0].uv.x.toFixed(2)}},${{hits[0].uv.y.toFixed(2)}})`);}}
    }}
    return;
  }}
  if(activeTool==='fluid'){{
    // Soak / sweat / slime / dry works on EVERYTHING — garments, live-attached assets, skin & hair!
    const visAll=getAllEditableMeshes().filter(m=>m.visible);
    const hits=rc.intersectObjects(visAll,false);
    if(hits.length && hits[0].uv){{
      brushing=true; ctl.enabled=false;
      paintFluidUV(hits[0].object, hits[0].uv);
      if(isHairName(hits[0].object.name)){{
        const hEl=document.getElementById('hm-drp');
        if(hEl){{hEl.value=String(Math.min(1.0, (+hEl.value)+(fluidStyle==='dry'?-0.08:0.06))); applyHairCombined();}}
      }}
      setStatus(`Fluid (${{fluidStyle}}) on ${{hits[0].object.name}}`);
    }}
    return;
  }}
  const hits=rc.intersectObjects(activeTool==='hair'?hairObjs.map(h=>h.mesh):(bodyObj?[bodyObj.mesh]:[]), false);
  if(!hits.length && !ev.shiftKey) return; // drag empty background to orbit smoothly!
  brushing=true; ctl.enabled=false; pushUndo();
  const anchor=(activeTool==='hair')?headCenter:new THREE.Vector3(0,0.9,0);
  const p=hits.length?hits[0].point.clone():anchor;
  dPlane.setFromNormalAndCoplanarPoint(cam.position.clone().sub(p).normalize(), p);
  lastHit=p;
}});
renderer.domElement.addEventListener('pointermove', ev=>{{
  if(activeTool!=='orbit'){{
    ring.style.display='block'; ring.style.left=ev.clientX+'px'; ring.style.top=ev.clientY+'px';
    const px=Math.max(20,(+document.getElementById('b-rad').value)*440);
    ring.style.width=px+'px'; ring.style.height=px+'px';
    ring.style.borderColor=activeTool==='fluid'?'#38bdf8':(activeTool==='tear'?'#f472b6':(activeTool==='body'?'#34d399':(hairBrush==='freeze'?'#38bdf8':'#a78bfa')));
  }} else ring.style.display='none';
  if(!brushing) return;
  ptrRay(ev);
  if(activeTool==='tear'){{
    const visGarments=Array.from(clothMap.values()).filter(c=>c.mesh.visible).map(c=>c.mesh);
    const hits=rc.intersectObjects(visGarments,false);
    if(hits.length && hits[0].uv){{
      const en=clothMap.get(hits[0].object.name);
      if(en){{selectGarmentFn(en.mesh.name, false); paintTearUV(en, hits[0].uv);}}
    }}
    return;
  }}
  if(activeTool==='fluid'){{
    const visAll=getAllEditableMeshes().filter(m=>m.visible);
    const hits=rc.intersectObjects(visAll,false);
    if(hits.length && hits[0].uv) paintFluidUV(hits[0].object, hits[0].uv);
    return;
  }}
  if(!lastHit) return;
  const hit=new THREE.Vector3(); if(!rc.ray.intersectPlane(dPlane,hit)) return;
  const delta=hit.clone().sub(lastHit), rad=+document.getElementById('b-rad').value, str=+document.getElementById('b-str').value;
  if(activeTool==='hair'){{
    const gStiff=+document.getElementById('b-stiff').value; let moved=0;
    hairObjs.forEach(h=>{{
      const m=h.mesh, base=h.sculptPos, fm=h.freezeMask, invM=m.matrixWorld.clone().invert();
      for(let i=0;i<base.length;i+=3){{
        tmpW.set(base[i],base[i+1],base[i+2]).applyMatrix4(m.matrixWorld);
        const d=tmpW.distanceTo(hit);
        if(d<rad){{
          const vi=i/3, f=Math.pow(1-d/rad,2)*str;
          if(hairBrush==='freeze'){{fm[vi]=Math.min(1,fm[vi]+f*1.4); moved++; continue;}}
          if(hairBrush==='unfreeze'){{fm[vi]=Math.max(0,fm[vi]-f*1.6); moved++; continue;}}
          if(hairBrush==='remove'){{tmpW.lerp(headCenter,f*0.28); tmpW.applyMatrix4(invM); base[i]=tmpW.x; base[i+1]=tmpW.y; base[i+2]=tmpW.z; moved++; continue;}}
          const w=f*(1-fm[vi])*(1-gStiff*0.8); if(w<1e-4) continue;
          if(hairBrush==='comb') tmpW.addScaledVector(delta,w*1.75);
          else if(hairBrush==='grab_ends'){{const tb=Math.max(0.15,(h.maxY-tmpW.y)/Math.max(0.08,h.maxY-h.minY)); tmpW.addScaledVector(delta,w*2.4*tb);}}
          else if(hairBrush==='puff'||hairBrush==='graft') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(),w*(hairBrush==='graft'?0.022:0.014));
          else if(hairBrush==='flatten') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(),-w*0.014);
          else if(hairBrush==='lengthen') tmpW.y-=w*0.018;
          else if(hairBrush==='cut') tmpW.y+=w*0.018;
          else if(hairBrush==='curl'){{tmpW.x+=Math.sin(tmpW.y*48)*w*0.009; tmpW.z+=Math.cos(tmpW.y*48)*w*0.009;}}
          pushOutOfHead(tmpW); tmpW.applyMatrix4(invM); base[i]=tmpW.x; base[i+1]=tmpW.y; base[i+2]=tmpW.z; moved++;
        }}
      }}
    }});
    if(moved) applyHairCombined();
  }} else if(activeTool==='body' && bodyObj){{
    const sym=document.getElementById('bb-sym').checked, fitCl=document.getElementById('bb-fit').checked;
    const targets=[bodyObj.mesh].concat(fitCl?Array.from(clothMap.values()).filter(c=>c.mesh.visible).map(c=>c.mesh):[]);
    const hitsPts=sym?[hit,new THREE.Vector3(-hit.x,hit.y,hit.z)]:[hit];
    const dVecs=sym?[delta,new THREE.Vector3(-delta.x,delta.y,delta.z)]:[delta];
    const maxDisp=(+document.getElementById('bb-clamp').value||9)*0.01;
    targets.forEach(mesh=>{{
      const pa=mesh.geometry.attributes.position, na=mesh.geometry.attributes.normal;
      const arr=pa.array, narr=na?na.array:null, invM=mesh.matrixWorld.clone().invert();
      const origA=mesh.userData.origPos || (mesh===bodyObj.mesh?bodyObj.origPos:null);
      const adj=mesh.userData.adj;
      let moved=false;
      for(let i=0;i<arr.length;i+=3){{
        tmpW.set(arr[i],arr[i+1],arr[i+2]).applyMatrix4(mesh.matrixWorld);
        let vMoved=false;
        for(let hi=0;hi<hitsPts.length;hi++){{
          const hp=hitsPts[hi], dv=dVecs[hi], d=tmpW.distanceTo(hp);
          if(d<rad){{
            const f=Math.pow(1-d/rad,2)*str*0.012;
            if(bodyBrush==='grab') tmpW.addScaledVector(dv, Math.pow(1-d/rad,2)*str*1.0);
            else if(bodyBrush==='pinch') tmpW.lerp(hp, Math.min(0.18, f*6.0));
            else if(bodyBrush==='smooth' && adj){{
              const vi=i/3, nb=adj[vi];
              if(nb && nb.length){{
                let ax=0,ay=0,az=0;
                for(let k=0;k<nb.length;k++){{const j=nb[k]*3; ax+=arr[j]; ay+=arr[j+1]; az+=arr[j+2];}}
                const invL=1/nb.length, sm=Math.min(0.35, f*14.0);
                tmpW.set(arr[i]+(ax*invL-arr[i])*sm, arr[i+1]+(ay*invL-arr[i+1])*sm, arr[i+2]+(az*invL-arr[i+2])*sm).applyMatrix4(mesh.matrixWorld);
              }}
            }} else if(narr){{
              tmpN.set(narr[i],narr[i+1],narr[i+2]).transformDirection(mesh.matrixWorld);
              tmpW.addScaledVector(tmpN, bodyBrush==='deflate'?-f:f);
            }}
            vMoved=true;
          }}
        }}
        if(vMoved){{
          tmpW.applyMatrix4(invM);
          if(origA){{
            const dx=tmpW.x-origA[i], dy=tmpW.y-origA[i+1], dz=tmpW.z-origA[i+2];
            const dl=Math.hypot(dx,dy,dz);
            if(dl>maxDisp){{const k=maxDisp/dl; tmpW.set(origA[i]+dx*k, origA[i+1]+dy*k, origA[i+2]+dz*k);}}
          }}
          arr[i]=tmpW.x; arr[i+1]=tmpW.y; arr[i+2]=tmpW.z; moved=true;
        }}
      }}
      if(moved){{pa.needsUpdate=true; mesh.geometry.computeVertexNormals();}}
    }});
  }}
  lastHit.copy(hit);
}});
addEventListener('pointerup',()=>{{brushing=false; lastHit=null; ctl.enabled=true;}});

function makeCleanSlider(parent,id,label,initV,min,max,step,fmt,onChange){{
  const wrap=document.createElement('div'); wrap.className='srow';
  const top=document.createElement('div'); top.className='srow-top';
  const spL=document.createElement('span'); spL.textContent=label;
  const spV=document.createElement('span'); spV.className='srow-val'; spV.textContent=fmt(initV);
  top.appendChild(spL); top.appendChild(spV);
  const inp=document.createElement('input'); inp.type='range'; inp.min=min; inp.max=max; inp.step=step; inp.value=String(initV);
  inp.oninput=()=>{{const v=+inp.value; spV.textContent=fmt(v); onChange(v);}};
  wrap.appendChild(top); wrap.appendChild(inp); parent.appendChild(wrap);
  bodySliderMap[id]=inp; return inp;
}}

new GLTFLoader().load('{model_filename}',(gltf)=>{{
  const root=gltf.scene; rootObj=root; scene.add(root);
  const box=new THREE.Box3().setFromObject(root); const sz=box.getSize(new THREE.Vector3()); const ctr=box.getCenter(new THREE.Vector3());
  headCenter.set(ctr.x, box.max.y-sz.y*0.095, ctr.z);
  ctl.target.copy(ctr); cam.position.set(ctr.x+sz.y*0.48, ctr.y+sz.y*0.14, ctr.z+sz.y*1.68); ctl.update();
  if(gltf.animations.length){{
    mixer=new THREE.AnimationMixer(root);
    const sel=document.createElement('select');
    gltf.animations.forEach((a,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=a.name;sel.appendChild(o);}});
    const play=(i)=>{{if(curAction)curAction.stop();curAction=mixer.clipAction(gltf.animations[i]);curAction.play();}};
    sel.onchange=()=>play(+sel.value); play(0);
    const r=document.createElement('label'); r.innerHTML='<span>Clip</span>'; r.appendChild(sel); document.getElementById('clip-box').appendChild(r);
  }}
  const morphNames=new Set(), layerList=document.getElementById('layer-list'), fabSel=document.getElementById('fab-target'), cbs=[], layerRows=[], layerTags=[];
  root.traverse(o=>{{
    if(o.isBone && /spine_03|spine02|pelvis/i.test(o.name) && (!chestBone||/spine_03/i.test(o.name))) chestBone=o;
    if(o.isMesh){{
      layerMeshes.push(o);
      if(!isGarment(o.name) && fabSel){{const fo=document.createElement('option'); fo.value=o.name; fo.textContent=o.name; fabSel.appendChild(fo);}}
      const li=document.createElement('label'); li.className='layer-item';
      const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=true;
      cb.onchange=()=>{{o.visible=cb.checked; syncOutfitUI();}}; cbs.push(cb);
      li.appendChild(cb);
      const sp=document.createElement('span'); sp.textContent=o.name; sp.style.flex='1';
      sp.onclick=(ev)=>{{if(isGarment(o.name)){{ev.preventDefault(); selectGarmentFn(o.name, true);}}}};
      li.appendChild(sp);
      const tg=document.createElement('span'); tg.className='layer-tag'; li.appendChild(tg);
      layerList.appendChild(li); layerRows.push(li); layerTags.push(tg);
      if(o.material){{
        const nm=o.name.toLowerCase();
        const isCutout=/(long01|hair|braid|bob|beard|dress)/i.test(nm);
        const isHairObj=/(long01|hair|braid|bob|beard)/i.test(nm);
        // CRITICAL: Never leave solid body/garments in Three.js transparent BLEND queue (fixes angle-dependent disappearing/inside-out!)
        o.material=o.material.clone();
        o.material.transparent=false;
        o.material.depthWrite=true;
        o.material.opacity=1.0;
        if(isCutout){{
          o.material.alphaTest=isHairObj?0.40:0.45;
          o.material.side=THREE.DoubleSide;
        }} else {{
          o.material.alphaTest=0.0;
          o.material.side=THREE.DoubleSide;
        }}
        o.material.needsUpdate=true;
      }}
      if(isBodyName(o.name)){{
        o.geometry=o.geometry.clone();
        const op=new Float32Array(o.geometry.attributes.position.array);
        o.userData.origPos=op;
        // Precompute 1-ring neighbor adjacency for real Laplacian smoothing (zero pinching!)
        const ix=o.geometry.index, nV=op.length/3, adj=Array.from({{length:nV}},()=>[]);
        if(ix){{
          const ia=ix.array;
          for(let k=0;k<ia.length;k+=3){{const a=ia[k],b=ia[k+1],c=ia[k+2]; adj[a].push(b,c); adj[b].push(a,c); adj[c].push(a,b);}}
        }}
        o.userData.adj=adj;
        bodyObj={{mesh:o,origPos:op}};
      }}
      if(isGarment(o.name) && o.material){{
        o.geometry=o.geometry.clone();
        o.userData.origPos=new Float32Array(o.geometry.attributes.position.array);
        if(!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
        o.userData.origNrm=new Float32Array(o.geometry.attributes.normal.array);
        clothMap.set(o.name,{{mesh:o,mat:o.material,origMap:o.material.map,origRough:o.material.roughness,origMetal:o.material.metalness,origAlphaMap:o.material.alphaMap,origAlphaTest:o.material.alphaTest,fabric:'original',hasPattern:false,hasPaintedTear:false,tearCanvas:null,tearTex:null,patCanvas:null,patTex:null,compCanvas:null,compTex:null,lastThick:0}});
        const opt=document.createElement('option'); opt.value=o.name; opt.textContent=o.name; fabSel.appendChild(opt);
      }}
      if(isHairName(o.name)){{
        o.geometry=o.geometry.clone();
        const arr=o.geometry.attributes.position.array; let mnY=1e9,mxY=-1e9,cx=0,cz=0; const nV=arr.length/3;
        for(let i=0;i<arr.length;i+=3){{if(arr[i+1]<mnY)mnY=arr[i+1];if(arr[i+1]>mxY)mxY=arr[i+1];cx+=arr[i];cz+=arr[i+2];}}
        hairObjs.push({{mesh:o,origPos:new Float32Array(arr),sculptPos:new Float32Array(arr),freezeMask:new Float32Array(nV),minY:mnY,maxY:mxY,cx:cx/Math.max(1,nV),cz:cz/Math.max(1,nV),origMap:o.material.map,origAlpha:false,origCanvas:null,origData:null,workCanvas:null,workTex:null}});
      }}
      if(o.morphTargetDictionary){{morphMeshes.push(o); Object.keys(o.morphTargetDictionary).forEach(k=>morphNames.add(k));}}
    }}
  }});
  // Mutually exclusive Base Hairstyle Switcher (works on BOTH node names & raw mesh names!)
  let activeHairName=hairObjs.length?(hairObjs.find(h=>/^(hair|mhair02|o4saken_long01)$/i.test(h.mesh.name))||hairObjs[0]).mesh.name:'';
  const hsRow=document.getElementById('hair-styles');
  const HAIR_LABELS={{
    hair:'Classic', mhair02:'Slick', short_messy:'Messy', hair_05:'Spiky', hair_06:'Layered',
    junglebookhair:'Shaggy', hair_bun_brown:'Man Bun', o4saken_long01:'Long Waves',
    bob_curled_under_bangs:'Bob', frenchbraid1mh01:'French Braid', double_mhbraid:'Double Braid',
    rev_fr_braidbun1:'Braid Bun', animehair:'Anime',
  }};
  const niceHair=(nm)=>HAIR_LABELS[nm.toLowerCase()]||(nm.replace(/^Hair/i,'')||'Classic');
  function setActiveHair(name){{
    activeHairName=name;
    hairObjs.forEach(h=>{{
      const v=(h.mesh.name===name);
      h.mesh.visible=v;
      const idx=layerMeshes.indexOf(h.mesh);
      if(idx>=0 && cbs[idx]) cbs[idx].checked=v;
    }});
    if(hsRow) hsRow.querySelectorAll('button').forEach(b=>b.classList.toggle('out-on', b.dataset.h===name));
    setStatus('Hairstyle: '+niceHair(name));
  }}
  if(hsRow) hairObjs.forEach(h=>{{
    const b=document.createElement('button');
    b.textContent=niceHair(h.mesh.name);
    b.dataset.h=h.mesh.name;
    b.onclick=()=>setActiveHair(h.mesh.name);
    hsRow.appendChild(b);
  }});

  // Mutually exclusive Facial Hair / Beard Switcher (independent from Hairstyle; None hides ALL 5!)
  const beardMeshes=layerMeshes.filter(m=>isBeardName(m.name));
  let activeBeardName='';
  const bdCard=document.getElementById('beard-card');
  const bdRow=document.getElementById('beard-styles');
  const BEARD_LABELS={{
    moustacheviking:'Mustache', beardmustache:'Mustache', scruffy_beard:'Scruffy', beardscruffy:'Scruffy',
    faun_beard:'Goatee', beardgoatee:'Goatee', beard_sigmund:'Short', beardshort:'Short',
    beardviking:'Viking',
  }};
  const niceBeard=(nm)=>BEARD_LABELS[nm.toLowerCase()]||(nm.replace(/^Beard/i,'')||'Beard');
  function setActiveBeard(name){{
    activeBeardName=name||'';
    beardMeshes.forEach(m=>{{
      const v=Boolean(activeBeardName && m.name===activeBeardName);
      m.visible=v;
      const idx=layerMeshes.indexOf(m);
      if(idx>=0 && cbs[idx]) cbs[idx].checked=v;
    }});
    if(bdRow) bdRow.querySelectorAll('button').forEach(b=>b.classList.toggle('out-on', b.dataset.bd===(activeBeardName||'__none__')));
    setStatus('Beard: '+(activeBeardName?niceBeard(activeBeardName):'None (Clean Shaven)'));
  }}
  if(beardMeshes.length && bdCard && bdRow){{
    bdCard.style.display='';
    const bNone=document.createElement('button'); bNone.textContent='None'; bNone.dataset.bd='__none__';
    bNone.onclick=()=>setActiveBeard(''); bdRow.appendChild(bNone);
    beardMeshes.forEach(m=>{{
      const b=document.createElement('button'); b.textContent=niceBeard(m.name); b.dataset.bd=m.name;
      b.onclick=()=>setActiveBeard(m.name); bdRow.appendChild(b);
    }});
    setActiveBeard('');
  }}

  // Live Skin Tone swatches & custom tint picker
  const skinRow=document.getElementById('skin-swatches'), skinCol=document.getElementById('skin-col');
  const applySkinTone=(hex,nm)=>{{
    if(!bodyObj || !bodyObj.mesh || !bodyObj.mesh.material) return;
    bodyObj.mesh.material.color.set(hex); bodyObj.mesh.material.needsUpdate=true;
    setStatus('Skin Tone: '+(nm||hex));
  }};
  if(skinRow)[['#ffffff','Natural'],['#ffe8dc','Porcelain'],['#f5d0b5','Fair'],['#e0b18c','Warm'],['#c68d60','Bronze'],['#b79f78','Olive'],['#7a5036','Deep'],['#d9e6f2','Pale Elf'],['#a8b5be','Ash'],['#95b38c','Sage']].forEach(([hex,nm])=>{{
    const b=document.createElement('button'); b.className='swatch'; b.style.background=hex; b.title=nm;
    b.onclick=()=>{{if(skinCol) skinCol.value=hex; applySkinTone(hex,nm);}};
    skinRow.appendChild(b);
  }});
  if(skinCol) skinCol.addEventListener('input',e=>applySkinTone(e.target.value,e.target.value));

  // Live External Asset Attachment (.glb / .gltf) -> auto-rebinds SkinnedMesh to character rig + per-item hide/remove!
  const attList=[], attFile=document.getElementById('att-file'), attBone=document.getElementById('att-bone'), attStatus=document.getElementById('att-status'), attListEl=document.getElementById('att-list');
  let selAttIdx=-1;
  const attS=document.getElementById('att-scale'), attX=document.getElementById('att-x'), attY=document.getElementById('att-y'), attZ=document.getElementById('att-z'), attRX=document.getElementById('att-rx'), attRY=document.getElementById('att-ry'), attRZ=document.getElementById('att-rz');
  let gizmoMode='off';
  const _wPos=new THREE.Vector3(), _wQuat=new THREE.Quaternion(), _boneRestInv=new Map();
  const getBoneMap=()=>{{
    const bm=new Map();
    if(rootObj) rootObj.traverse(n=>{{if(n.isBone) bm.set(n.name.toLowerCase(), n);}});
    return bm;
  }};
  const findBoneObj=(key)=>{{
    if(key==='root'||!rootObj) return rootObj||scene;
    let hit=null;
    rootObj.traverse(n=>{{if(!hit && n.isBone && n.name.toLowerCase().includes(key.toLowerCase())) hit=n;}});
    return hit||rootObj||scene;
  }};
  // Upright world-axis socket glued to a moving bone (zero sideways bone-twist on X/Y/Z sliders!)
  const makeBoneSocket=(boneKey, label)=>{{
    const bone=findBoneObj(boneKey);
    const sock=new THREE.Group(); sock.name='sock_'+label;
    bone.getWorldPosition(_wPos);
    sock.position.copy(_wPos);
    if(boneKey!=='root' && bone.isBone){{
      bone.getWorldQuaternion(_wQuat);
      if(!_boneRestInv.has(bone.uuid)) _boneRestInv.set(bone.uuid, _wQuat.clone().invert());
      sock.userData.bone=bone;
      sock.userData.restInv=_boneRestInv.get(bone.uuid);
    }}
    scene.add(sock);
    return sock;
  }};
  window.__updateBoneSockets=()=>{{
    attList.forEach(it=>{{
      if(!it.socket || !it.socket.userData.bone) return;
      const b=it.socket.userData.bone;
      b.getWorldPosition(_wPos);
      it.socket.position.copy(_wPos);
      b.getWorldQuaternion(_wQuat);
      it.socket.quaternion.copy(_wQuat).multiply(it.socket.userData.restInv);
    }});
  }};
  const syncSlidersFromObj=(it)=>{{
    if(!it) return;
    it.x=it.obj.position.x; it.y=it.obj.position.y; it.z=it.obj.position.z;
    it.rx=Math.round(it.obj.rotation.x*180/Math.PI); it.ry=Math.round(it.obj.rotation.y*180/Math.PI); it.rz=Math.round(it.obj.rotation.z*180/Math.PI);
    it.scale=+it.obj.scale.x.toFixed(2);
    attX.value=it.x; attY.value=it.y; attZ.value=it.z;
    if(attRX) attRX.value=it.rx; attRY.value=it.ry; if(attRZ) attRZ.value=it.rz;
    attS.value=it.scale;
  }};
  gizmo.addEventListener('objectChange',()=>{{if(selAttIdx>=0 && attList[selAttIdx]) syncSlidersFromObj(attList[selAttIdx]);}});
  const setGizmoMode=(m)=>{{
    gizmoMode=m;
    document.querySelectorAll('#gizmo-modes button').forEach(b=>b.classList.toggle('out-on',b.dataset.gz===m));
    if(m==='off' || selAttIdx<0 || !attList[selAttIdx]){{gizmo.detach(); return;}}
    const it=attList[selAttIdx];
    if(it.skinned){{setStatus('Click Move on item in list to adjust with Gizmo!'); gizmo.detach(); return;}}
    gizmo.setMode(m);
    gizmo.setSpace('world');
    gizmo.attach(it.obj);
    setStatus('Gizmo ('+m+', world axes): '+it.name);
  }};
  document.querySelectorAll('#gizmo-modes button').forEach(b=>b.onclick=()=>setGizmoMode(b.dataset.gz));
  // Live Cloth, Layer List, Sculpt Adjacency & Morph-Sync Registration for attached / bound wearables!
  const attLayerRows=new Map();
  let _bodyRestGrid=null;
  const getBodyRestGrid=()=>{{
    if(_bodyRestGrid) return _bodyRestGrid;
    const bMesh=(bodyObj && bodyObj.mesh && bodyObj.mesh.geometry && bodyObj.mesh.geometry.attributes.position)?bodyObj.mesh:null;
    if(!bMesh) return null;
    const pa=bMesh.geometry.attributes.position, n=pa.count, CELL=0.065;
    const grid=new Map();
    for(let i=0;i<n;i++){{
      const x=pa.getX(i), y=pa.getY(i), z=pa.getZ(i);
      const k=`${{Math.floor(x/CELL)}},${{Math.floor(y/CELL)}},${{Math.floor(z/CELL)}}`;
      let arr=grid.get(k); if(!arr){{arr=[]; grid.set(k,arr);}}
      arr.push(i);
    }}
    _bodyRestGrid={{mesh:bMesh, pa, n, CELL, grid}};
    return _bodyRestGrid;
  }};
  const transferBodyMorphs=(mesh)=>{{
    if(!mesh || !mesh.isMesh || !mesh.geometry) return 0;
    const bg=getBodyRestGrid(); if(!bg) return 0;
    const bGeo=bg.mesh.geometry, bDict=bGeo.morphTargetDictionary||bg.mesh.morphTargetDictionary;
    const bAttrs=bGeo.morphAttributes && bGeo.morphAttributes.position;
    if(!bDict || !bAttrs || !bAttrs.length) return 0;
    const pos=mesh.geometry.attributes.position; if(!pos) return 0;
    const nV=pos.count, mCount=bAttrs.length;
    const bPa=bg.pa, CELL=bg.CELL, grid=bg.grid;
    const nearIdx=new Int32Array(nV), nearW=new Float32Array(nV);
    for(let i=0;i<nV;i++){{
      const wx=pos.getX(i), wy=pos.getY(i), wz=pos.getZ(i);
      const cx=Math.floor(wx/CELL), cy=Math.floor(wy/CELL), cz=Math.floor(wz/CELL);
      const sideSign=(Math.abs(wx)>0.025)?(wx>0?1:-1):0;
      let bestI=0, bestD2=1e9;
      for(let rad=1;rad<=3;rad++){{
        for(let dx=-rad;dx<=rad;dx++){{
          for(let dy=-rad;dy<=rad;dy++){{
            for(let dz=-rad;dz<=rad;dz++){{
              if(rad>1 && Math.abs(dx)<rad && Math.abs(dy)<rad && Math.abs(dz)<rad) continue;
              const bucket=grid.get(`${{cx+dx}},${{cy+dy}},${{cz+dz}}`);
              if(!bucket) continue;
              for(let bi=0;bi<bucket.length;bi++){{
                const idx=bucket[bi];
                const bx=bPa.getX(idx);
                if(sideSign!==0 && (bx*sideSign)<0.0) continue;
                const rx=wx-bx, ry=wy-bPa.getY(idx), rz=wz-bPa.getZ(idx);
                const d2=rx*rx+ry*ry+rz*rz;
                if(d2<bestD2){{bestD2=d2; bestI=idx;}}
              }}
            }}
          }}
        }}
        if(bestD2<0.02) break;
      }}
      if(bestD2>1e8){{
        for(let bi=0;bi<bg.n;bi++){{
          const rx=wx-bPa.getX(bi), ry=wy-bPa.getY(bi), rz=wz-bPa.getZ(bi);
          const d2=rx*rx+ry*ry+rz*rz;
          if(d2<bestD2){{bestD2=d2; bestI=bi;}}
        }}
      }}
      nearIdx[i]=bestI;
      nearW[i]=1.0/(1.0+bestD2/(0.14*0.14));
    }}
    const newMorphs=[];
    const bRel=Boolean(bGeo.morphTargetsRelative);
    for(let mi=0;mi<mCount;mi++){{
      const srcAttr=bAttrs[mi];
      const outArr=new Float32Array(nV*3);
      for(let i=0;i<nV;i++){{
        const bi=nearIdx[i], w=nearW[i];
        const dx=bRel?srcAttr.getX(bi):(srcAttr.getX(bi)-bPa.getX(bi));
        const dy=bRel?srcAttr.getY(bi):(srcAttr.getY(bi)-bPa.getY(bi));
        const dz=bRel?srcAttr.getZ(bi):(srcAttr.getZ(bi)-bPa.getZ(bi));
        const o=i*3;
        outArr[o]=dx*w; outArr[o+1]=dy*w; outArr[o+2]=dz*w;
      }}
      newMorphs.push(new THREE.Float32BufferAttribute(outArr,3));
    }}
    mesh.geometry.morphTargetsRelative=true;
    mesh.geometry.morphAttributes.position=newMorphs;
    mesh.morphTargetDictionary=Object.assign({{}}, bDict);
    mesh.morphTargetInfluences=bg.mesh.morphTargetInfluences?bg.mesh.morphTargetInfluences.slice():new Array(mCount).fill(0);
    if(!morphMeshes.includes(mesh)) morphMeshes.push(mesh);
    return mCount;
  }};
  const buildMeshAdj=(geo)=>{{
    if(!geo || !geo.attributes || !geo.attributes.position) return null;
    const n=geo.attributes.position.count;
    const adj=Array.from({{length:n}},()=>[]);
    const ix=geo.index;
    if(ix){{
      const ia=ix.array;
      for(let k=0;k<ia.length;k+=3){{
        const a=ia[k], b=ia[k+1], c=ia[k+2];
        adj[a].push(b,c); adj[b].push(a,c); adj[c].push(a,b);
      }}
    }}
    return adj;
  }};
  const registerClothEntry=(mesh, key, displayLabel, syncMorphs)=>{{
    if(!mesh || !mesh.isMesh || !mesh.material) return null;
    if(Array.isArray(mesh.material)) mesh.material=mesh.material[0].clone();
    else mesh.material=mesh.material.clone();
    const mat=mesh.material;
    mat.side=THREE.DoubleSide;
    mat.depthWrite=true;
    mat.transparent=false;
    mat.needsUpdate=true;
    mesh.name=key;
    if(mesh.geometry && mesh.geometry.attributes && mesh.geometry.attributes.position){{
      mesh.userData.origPos=new Float32Array(mesh.geometry.attributes.position.array);
      if(!mesh.geometry.attributes.normal) mesh.geometry.computeVertexNormals();
      mesh.userData.origNrm=new Float32Array(mesh.geometry.attributes.normal.array);
      if(!mesh.userData.adj) mesh.userData.adj=buildMeshAdj(mesh.geometry);
    }}
    if(syncMorphs) transferBodyMorphs(mesh);
    const entry={{mesh:mesh,mat:mat,origMap:mat.map,origRough:mat.roughness??0.5,origMetal:mat.metalness??0.05,origAlphaMap:mat.alphaMap||null,origAlphaTest:mat.alphaTest||0,fabric:'original',hasPattern:false,hasPaintedTear:false,tearCanvas:null,tearTex:null,patCanvas:null,patTex:null,compCanvas:null,compTex:null,lastThick:0}};
    clothMap.set(key, entry);
    if(fabSel && !Array.from(fabSel.options).some(op=>op.value===key)){{
      const opt=document.createElement('option'); opt.value=key; opt.textContent='★ '+(displayLabel||key);
      fabSel.appendChild(opt);
    }}
    if(layerList && !attLayerRows.has(key)){{
      const li=document.createElement('label'); li.className='layer-item';
      const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=Boolean(mesh.visible);
      cb.onchange=()=>{{mesh.visible=cb.checked; syncOutfitUI();}};
      li.appendChild(cb);
      const sp=document.createElement('span'); sp.textContent='★ '+(displayLabel||key); sp.style.flex='1';
      sp.onclick=(ev)=>{{ev.preventDefault(); selectGarmentFn(key, true, false);}};
      li.appendChild(sp);
      const tg=document.createElement('span'); tg.className='layer-tag'; li.appendChild(tg);
      layerList.appendChild(li);
      attLayerRows.set(key, {{li, cb, tg, mesh}});
    }}
    return key;
  }};
  const unregisterClothEntry=(key)=>{{
    if(!key) return;
    const prev=clothMap.get(key);
    if(prev && prev.mesh){{
      const mi=morphMeshes.indexOf(prev.mesh);
      if(mi>=0) morphMeshes.splice(mi,1);
    }}
    clothMap.delete(key);
    meshFxMap.delete(key);
    wetMap.delete(key);
    const lr=attLayerRows.get(key);
    if(lr){{if(lr.li && lr.li.parentNode) lr.li.parentNode.removeChild(lr.li); attLayerRows.delete(key);}}
    if(fabSel){{
      Array.from(fabSel.options).forEach(op=>{{if(op.value===key) op.remove();}});
      if(fabSel.value===key || !Array.from(fabSel.options).some(op=>op.value===fabSel.value)) fabSel.value='__all__';
    }}
  }};
  const unregisterItemCloth=(it)=>{{
    if(!it || !it.clothKeys) return;
    it.clothKeys.forEach(k=>unregisterClothEntry(k));
    it.clothKeys=[];
  }};
  const registerItemMeshes=(it, rootNode, syncMorphs)=>{{
    unregisterItemCloth(it);
    it.clothKeys=[];
    const safe=(it.name||'asset').replace(/[^a-zA-Z0-9_-]+/g,'_').replace(/^_+|_+$/g,'').slice(0,28)||'asset';
    let mi=0;
    rootNode.traverse(c=>{{
      if(!c.isMesh) return;
      const key=`att_${{safe}}_${{mi++}}_${{Math.floor(Math.random()*900+100)}}`;
      const lbl=mi===1?it.name:`${{it.name}} #${{mi}}`;
      const k=registerClothEntry(c, key, lbl, Boolean(syncMorphs));
      if(k) it.clothKeys.push(k);
    }});
  }};

  // Multi-Bone Live Auto-Skinner (4-influence IDW to bone segments, zero Blender round-trip!)
  const MB_KEY_BONES=['pelvis','spine_01','spine_02','spine_03','neck_01','head','clavicle_l','clavicle_r','upperarm_l','upperarm_r','lowerarm_l','lowerarm_r','hand_l','hand_r','thigh_l','thigh_r','calf_l','calf_r','foot_l','foot_r'];
  const MB_PRESETS={{
    torso:['pelvis','spine_01','spine_02','spine_03','clavicle_l','clavicle_r'],
    jacket:['pelvis','spine_01','spine_02','spine_03','neck_01','clavicle_l','clavicle_r','upperarm_l','upperarm_r','lowerarm_l','lowerarm_r'],
    pants:['pelvis','thigh_l','thigh_r','calf_l','calf_r','foot_l','foot_r'],
    dress:['pelvis','spine_01','spine_02','spine_03','thigh_l','thigh_r','calf_l','calf_r'],
    arms:['clavicle_l','clavicle_r','upperarm_l','upperarm_r','lowerarm_l','lowerarm_r','hand_l','hand_r'],
    cape:['spine_02','spine_03','neck_01','clavicle_l','clavicle_r','pelvis','thigh_l','thigh_r'],
    full:MB_KEY_BONES.slice(),
  }};
  const mbSel=new Set(MB_PRESETS.full);
  const mbBonesEl=document.getElementById('mb-bones'), mbStatus=document.getElementById('mb-status'), mbFalloff=document.getElementById('mb-falloff'), mbModeEl=document.getElementById('mb-mode');
  const renderMbBones=()=>{{
    if(!mbBonesEl) return;
    mbBonesEl.innerHTML='';
    MB_KEY_BONES.forEach(bn=>{{
      const b=document.createElement('button');
      b.textContent=bn.replace('_0','').replace('_',' ');
      b.title=bn;
      b.style.cssText='padding:2px 5px;font-size:9px;border-radius:5px;border:1px solid '+(mbSel.has(bn)?'#5eead4':'rgba(120,148,180,.25)')+';background:'+(mbSel.has(bn)?'rgba(20,184,166,.26)':'rgba(15,23,34,.75)')+';color:'+(mbSel.has(bn)?'#ccfbf1':'#cbd5e1');
      b.onclick=()=>{{if(mbSel.has(bn)) mbSel.delete(bn); else mbSel.add(bn); document.querySelectorAll('#mb-presets button').forEach(x=>x.classList.remove('out-on')); renderMbBones();}};
      mbBonesEl.appendChild(b);
    }});
  }};
  document.querySelectorAll('#mb-presets button').forEach(btn=>btn.onclick=()=>{{
    const pk=btn.dataset.mbp, list=MB_PRESETS[pk]; if(!list) return;
    mbSel.clear(); list.forEach(x=>mbSel.add(x));
    document.querySelectorAll('#mb-presets button').forEach(x=>x.classList.toggle('out-on',x===btn));
    renderMbBones();
    if(mbStatus) mbStatus.textContent=`Selected ${{list.length}} bones (${{pk}})`;
  }});
  renderMbBones();

  // Closest distance from point p to segment (a -> b)
  const _distPtSeg=(px,py,pz,ax,ay,az,bx,by,bz)=>{{
    const vx=bx-ax, vy=by-ay, vz=bz-az;
    const lenSq=vx*vx+vy*vy+vz*vz;
    let t=0;
    if(lenSq>1e-8){{t=((px-ax)*vx+(py-ay)*vy+(pz-az)*vz)/lenSq; if(t<0)t=0; else if(t>1)t=1;}}
    const dx=px-(ax+t*vx), dy=py-(ay+t*vy), dz=pz-(az+t*vz);
    return Math.sqrt(dx*dx+dy*dy+dz*dz);
  }};

  const bindMultiBone=(it, boneNames)=>{{
    if(!it || !rootObj) return false;
    const bm=getBoneMap();
    const selBones=[], selNames=[];
    const uniq=Array.from(new Set(boneNames));
    uniq.forEach(nm=>{{
      let hit=bm.get(nm.toLowerCase());
      if(!hit){{for(const [k,v] of bm.entries()){{if(k.includes(nm.toLowerCase())){{hit=v; break;}}}}}}
      if(hit && !selBones.includes(hit)){{selBones.push(hit); selNames.push(nm);}}
    }});
    if(!selBones.length){{if(mbStatus) mbStatus.textContent='Pick at least 1 valid bone!'; return false;}}
    rootObj.updateMatrixWorld(true);
    it.obj.updateMatrixWorld(true);
    const meshes=[];
    it.obj.traverse(c=>{{if(c.isMesh) meshes.push(c);}});
    if(!meshes.length){{if(mbStatus) mbStatus.textContent='No meshes found on asset!'; return false;}}
    const t0=performance.now();
    const bodySkelMesh=(bodyObj && bodyObj.mesh && bodyObj.mesh.isSkinnedMesh && bodyObj.mesh.skeleton)?bodyObj.mesh:null;
    const wMode=(mbModeEl?mbModeEl.value:'surface');
    const useSurface=(wMode==='surface' && Boolean(bodySkelMesh));
    const allowedSet=new Set(selNames.map(n=>n.toLowerCase()));
    const isFullPreset=(allowedSet.size>=MB_KEY_BONES.length);
    const falloff=mbFalloff?+mbFalloff.value:3.0;
    const grp=new THREE.Group(); grp.name='mbskin_'+it.name;
    const newMeshes=[];
    let totVerts=0;
    const tv=new THREE.Vector3();
    const rootInv=rootObj.matrixWorld.clone().invert();

    if(useSurface){{
      // TRUE Anatomical Weight Transfer from bodyObj.mesh (zero inner-thigh/armpit gluing + exact animation rest-space invert!)
      const bMesh=bodySkelMesh;
      bMesh.updateMatrixWorld(true);
      const bSkel=bMesh.skeleton;
      const bBones=bSkel.bones, bInvs=bSkel.boneInverses, bN=bBones.length;
      const bPosAttr=bMesh.geometry.attributes.position;
      const bSI=bMesh.geometry.attributes.skinIndex;
      const bSW=bMesh.geometry.attributes.skinWeight;
      const bBind=bMesh.bindMatrix, bBindInv=bMesh.bindMatrixInverse;
      // Precompute skin matrices for all 53 bones in world space: M_j = bBones[j].matrixWorld * bInvs[j]
      const skinMats=[];
      const tmpM=new THREE.Matrix4();
      for(let j=0;j<bN;j++){{
        skinMats.push(tmpM.clone().multiplyMatrices(bBones[j].matrixWorld, bInvs[j]));
      }}
      // Allow fingers/toes automatically when Full Body, or when parent limb is selected!
      const boneAllowed=new Uint8Array(bN);
      const wantHandL=allowedSet.has('hand_l'), wantHandR=allowedSet.has('hand_r');
      const wantFootL=allowedSet.has('foot_l'), wantFootR=allowedSet.has('foot_r');
      const wantHead=allowedSet.has('head'), wantNeck=allowedSet.has('neck_01');
      let firstAllowedIdx=0;
      for(let j=0;j<bN;j++){{
        const bn=(bBones[j].name||'').toLowerCase();
        const isOk=isFullPreset || allowedSet.has(bn)
          || (wantHandL && bn.endsWith('_l') && /(index|middle|ring|pinky|thumb)/.test(bn))
          || (wantHandR && bn.endsWith('_r') && /(index|middle|ring|pinky|thumb)/.test(bn))
          || (wantFootL && bn==='ball_l') || (wantFootR && bn==='ball_r')
          || (wantNeck && bn==='head' && wantHead);
        boneAllowed[j]=isOk?1:0;
        if(isOk && firstAllowedIdx===0) firstAllowedIdx=j;
      }}
      // Spatial hash grid over posed body vertices for fast O(1) lookup (~10ms!)
      const bCount=bPosAttr.count;
      const bWX=new Float32Array(bCount), bWY=new Float32Array(bCount), bWZ=new Float32Array(bCount), bLX=new Float32Array(bCount);
      const CELL=0.065;
      const grid=new Map();
      const gKey=(ix,iy,iz)=>`${{ix}},${{iy}},${{iz}}`;
      const tl=new THREE.Vector3();
      for(let i=0;i<bCount;i++){{
        tv.fromBufferAttribute(bPosAttr,i);
        bMesh.applyBoneTransform(i, tv);
        tv.applyMatrix4(bMesh.matrixWorld);
        bWX[i]=tv.x; bWY[i]=tv.y; bWZ[i]=tv.z;
        tl.copy(tv).applyMatrix4(rootInv);
        bLX[i]=tl.x;
        const k=gKey(Math.floor(tv.x/CELL), Math.floor(tv.y/CELL), Math.floor(tv.z/CELL));
        let arr=grid.get(k);
        if(!arr){{arr=[]; grid.set(k,arr);}}
        arr.push(i);
      }}
      // Helper: query top-3 nearest body vertices (respecting L/R side when |x_local|>0.025!)
      const findNearestBody=(wx,wy,wz,lx)=>{{
        const cx=Math.floor(wx/CELL), cy=Math.floor(wy/CELL), cz=Math.floor(wz/CELL);
        const sideSign=(Math.abs(lx)>0.025)?(lx>0?1:-1):0;
        const res=[];
        for(let rad=1;rad<=4;rad++){{
          let foundAny=false;
          for(let dx=-rad;dx<=rad;dx++){{
            for(let dy=-rad;dy<=rad;dy++){{
              for(let dz=-rad;dz<=rad;dz++){{
                if(rad>1 && Math.abs(dx)<rad && Math.abs(dy)<rad && Math.abs(dz)<rad) continue;
                const bucket=grid.get(gKey(cx+dx,cy+dy,cz+dz));
                if(!bucket) continue;
                for(let bi=0;bi<bucket.length;bi++){{
                  const idx=bucket[bi];
                  if(sideSign!==0 && (bLX[idx]*sideSign)<0.0) continue;
                  const rx=wx-bWX[idx], ry=wy-bWY[idx], rz=wz-bWZ[idx];
                  const d2=rx*rx+ry*ry+rz*rz;
                  foundAny=true;
                  if(res.length<3 || d2<res[res.length-1].d2){{
                    res.push({{idx,d2}});
                    res.sort((a,b)=>a.d2-b.d2);
                    if(res.length>3) res.pop();
                  }}
                }}
              }}
            }}
          }}
          if(foundAny && res.length>=3) break;
        }}
        if(!res.length){{
          // Fallback without side constraint
          let bestIdx=0, bestD2=1e9;
          for(let i=0;i<bCount;i++){{
            const rx=wx-bWX[i], ry=wy-bWY[i], rz=wz-bWZ[i];
            const d2=rx*rx+ry*ry+rz*rz;
            if(d2<bestD2){{bestD2=d2; bestIdx=i;}}
          }}
          res.push({{idx:bestIdx,d2:bestD2}});
        }}
        return res;
      }};
      const blendMat=new THREE.Matrix4(), invBlendMat=new THREE.Matrix4();
      const bindMatClone=bBind.clone();
      const bMeshWorldInv=bMesh.matrixWorld.clone().invert();
      const bParent=bMesh.parent||rootObj;
      meshes.forEach(src=>{{
        src.updateMatrixWorld(true);
        const geo=src.geometry.clone();
        const pos=geo.attributes.position;
        const nV=pos.count; totVerts+=nV;
        const sIdx=new Uint16Array(nV*4);
        const sW=new Float32Array(nV*4);
        const wMap=new Map();
        for(let i=0;i<nV;i++){{
          tv.fromBufferAttribute(pos,i);
          if(src.isSkinnedMesh && src.skeleton) src.applyBoneTransform(i, tv);
          tv.applyMatrix4(src.matrixWorld);
          tl.copy(tv).applyMatrix4(rootInv);
          const near=findNearestBody(tv.x,tv.y,tv.z,tl.x);
          wMap.clear();
          for(let ni=0;ni<near.length;ni++){{
            const idx=near[ni].idx;
            const kw=1.0/(Math.sqrt(near[ni].d2)+0.004);
            for(let k=0;k<4;k++){{
              const jIdx=bSI.getComponent(idx,k);
              const wt=bSW.getComponent(idx,k);
              if(wt>1e-5 && boneAllowed[jIdx]) wMap.set(jIdx,(wMap.get(jIdx)||0)+kw*wt);
            }}
          }}
          let top=Array.from(wMap.entries()).sort((a,b)=>b[1]-a[1]).slice(0,4);
          if(!top.length) top=[[firstAllowedIdx,1.0]];
          let wSum=0; for(let k=0;k<top.length;k++) wSum+=top[k][1];
          const invSum=(wSum>1e-8)?(1.0/wSum):1.0;
          const base=i*4;
          for(let k=0;k<top.length;k++){{sIdx[base+k]=top[k][0]; sW[base+k]=top[k][1]*invSum;}}
          // Invert current posed skinning matrix back to REST/BIND space so binding mid-animation stays EXACT!
          const me=blendMat.elements; me.fill(0);
          for(let k=0;k<top.length;k++){{
            const w=top[k][1]*invSum;
            const smE=skinMats[top[k][0]].elements;
            for(let c=0;c<16;c++) me[c]+=w*smE[c];
          }}
          invBlendMat.copy(blendMat).invert();
          tv.applyMatrix4(bMeshWorldInv).applyMatrix4(bBind).applyMatrix4(invBlendMat).applyMatrix4(bBindInv);
          pos.setXYZ(i,tv.x,tv.y,tv.z);
        }}
        pos.needsUpdate=true;
        geo.computeVertexNormals();
        geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(sIdx,4));
        geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sW,4));
        const mat=Array.isArray(src.material)?src.material[0].clone():src.material.clone();
        mat.side=THREE.DoubleSide; mat.depthWrite=true; mat.transparent=false; mat.needsUpdate=true;
        const sm=new THREE.SkinnedMesh(geo, mat);
        sm.bindMode=THREE.AttachedBindMode;
        sm.bind(bSkel, bindMatClone);
        sm.frustumCulled=false;
        grp.add(sm);
        newMeshes.push(sm);
      }});
      if(gizmo.object===it.obj) gizmo.detach();
      if(it.socket && it.socket.parent) it.socket.parent.remove(it.socket);
      else if(it.obj && it.obj.parent) it.obj.parent.remove(it.obj);
      bParent.add(grp);
    }} else {{
      // Bone-Segment Distance IDW with L/R side safety (for capes, wings, loose props!)
      const bpA=[], bpB=[], invBinds=[], bSide=[];
      const tmpA=new THREE.Vector3(), tmpC=new THREE.Vector3(), tmpL=new THREE.Vector3();
      selBones.forEach(b=>{{
        b.getWorldPosition(tmpA);
        bpA.push(tmpA.clone());
        tmpL.copy(tmpA).applyMatrix4(rootInv);
        const bn=(b.name||'').toLowerCase();
        bSide.push(bn.endsWith('_l')||bn.endsWith('_r')?(tmpL.x>=0?1:-1):0);
        const kids=b.children.filter(ch=>ch.isBone);
        if(kids.length){{
          const avg=new THREE.Vector3();
          kids.forEach(ch=>{{ch.getWorldPosition(tmpC); avg.add(tmpC);}});
          avg.divideScalar(kids.length);
          bpB.push(avg);
        }} else {{
          bpB.push(tmpA.clone());
        }}
        invBinds.push(b.matrixWorld.clone().invert());
      }});
      const nB=selBones.length, kMax=Math.min(4,nB);
      const idMat=new THREE.Matrix4();
      const tl=new THREE.Vector3();
      meshes.forEach(src=>{{
        src.updateMatrixWorld(true);
        const geo=src.geometry.clone();
        const pos=geo.attributes.position;
        const nV=pos.count; totVerts+=nV;
        for(let i=0;i<nV;i++){{
          tv.fromBufferAttribute(pos,i);
          if(src.isSkinnedMesh && src.skeleton) src.applyBoneTransform(i, tv);
          tv.applyMatrix4(src.matrixWorld);
          pos.setXYZ(i,tv.x,tv.y,tv.z);
        }}
        pos.needsUpdate=true;
        geo.computeVertexNormals();
        const sIdx=new Uint16Array(nV*4);
        const sW=new Float32Array(nV*4);
        const bestD=new Float64Array(4);
        const bestI=new Int32Array(4);
        for(let i=0;i<nV;i++){{
          const px=pos.getX(i), py=pos.getY(i), pz=pos.getZ(i);
          tl.set(px,py,pz).applyMatrix4(rootInv);
          const vSide=(Math.abs(tl.x)>0.02)?(tl.x>0?1:-1):0;
          for(let k=0;k<4;k++){{bestD[k]=1e9; bestI[k]=0;}}
          for(let bi=0;bi<nB;bi++){{
            const a=bpA[bi], b=bpB[bi];
            let d=_distPtSeg(px,py,pz,a.x,a.y,a.z,b.x,b.y,b.z);
            if(vSide!==0 && bSide[bi]!==0 && vSide!==bSide[bi]) d+=0.35;
            // Prevent hanging arms/wrists in A-pose from grabbing torso/hip vertices in Distance mode!
            const bnLow=(selBones[bi].name||'').toLowerCase();
            if(/(upperarm|lowerarm|hand|index|middle|ring|pinky|thumb)/.test(bnLow) && Math.abs(tl.x)<0.16 && tl.y<1.18) d+=0.40;
            if(d<bestD[kMax-1]){{
              let ins=kMax-1;
              while(ins>0 && d<bestD[ins-1]){{bestD[ins]=bestD[ins-1]; bestI[ins]=bestI[ins-1]; ins--;}}
              bestD[ins]=d; bestI[ins]=bi;
            }}
          }}
          let wSum=0;
          const ws=[0,0,0,0];
          for(let k=0;k<kMax;k++){{
            const w=1.0/Math.pow(bestD[k]+0.035, falloff);
            ws[k]=w; wSum+=w;
          }}
          const inv=(wSum>1e-8)?(1.0/wSum):1.0;
          const base=i*4;
          for(let k=0;k<kMax;k++){{sIdx[base+k]=bestI[k]; sW[base+k]=ws[k]*inv;}}
        }}
        geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(sIdx,4));
        geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sW,4));
        const mat=Array.isArray(src.material)?src.material[0].clone():src.material.clone();
        mat.side=THREE.DoubleSide; mat.depthWrite=true; mat.transparent=false; mat.needsUpdate=true;
        const skel=new THREE.Skeleton(selBones, invBinds);
        const sm=new THREE.SkinnedMesh(geo, mat);
        sm.bind(skel, idMat);
        sm.frustumCulled=false;
        grp.add(sm);
        newMeshes.push(sm);
      }});
      if(gizmo.object===it.obj) gizmo.detach();
      if(it.socket && it.socket.parent) it.socket.parent.remove(it.socket);
      else if(it.obj && it.obj.parent) it.obj.parent.remove(it.obj);
      scene.add(grp);
    }}
    it.obj=grp; it.socket=null; it.skinned=true; it.multiBone=true; it.bone=(useSurface?'surface:':'multi:')+selNames.length;
    it.scale=1; it.x=0; it.y=0; it.z=0; it.rx=0; it.ry=0; it.rz=0;
    it.setVis=(v)=>{{grp.visible=v; newMeshes.forEach(m=>m.visible=v);}};
    it.remove=()=>{{unregisterItemCloth(it); if(grp.parent) grp.parent.remove(grp); if(it._url) URL.revokeObjectURL(it._url);}};
    registerItemMeshes(it, grp, useSurface);
    if(it.clothKeys.length) selectGarmentFn(it.clothKeys[0], true, false);
    syncSlidersFromObj(it);
    renderAttList();
    const ms=Math.round(performance.now()-t0);
    const nM=(it.clothKeys.length && clothMap.get(it.clothKeys[0])?.mesh?.morphTargetInfluences?.length)||0;
    const msg=`Bound ${{it.name}} (${{useSurface?'Surface':'Distance'}}, ${{selBones.length}} bones, ${{nM}} morphs, ${{totVerts.toLocaleString()}} verts, ${{ms}}ms) — ready in Surface & FX + Layers!`;
    if(mbStatus) mbStatus.textContent=msg;
    setStatus(msg);
    return true;
  }};
  const btnMbBind=document.getElementById('btn-mb-bind');
  if(btnMbBind) btnMbBind.onclick=()=>{{
    if(selAttIdx<0 || !attList[selAttIdx]){{if(mbStatus) mbStatus.textContent='Attach & select an asset first!'; return;}}
    const curIt=attList[selAttIdx];
    if(!curIt.skinned && curIt._savedSkin){{relockSavedSkin(curIt); return;}}
    bindMultiBone(curIt, Array.from(mbSel));
  }};

  // Always find the real 53-bone animated character SkinnedMesh (never fall back silently to a static mesh!)
  const getBodySkinnedMesh=()=>{{
    if(bodyObj && bodyObj.mesh && bodyObj.mesh.isSkinnedMesh && bodyObj.mesh.skeleton && bodyObj.mesh.skeleton.bones.length) return bodyObj.mesh;
    let best=null;
    layerMeshes.forEach(m=>{{
      if(m && m.isSkinnedMesh && m.skeleton && m.skeleton.bones.length){{
        if(!best || m.skeleton.bones.length>best.skeleton.bones.length) best=m;
      }}
    }});
    return best;
  }};
  // Bind ANY garment directly onto the character body's exact live THREE.Skeleton instance (shared bones + boneTexture!)
  // Remaps skinIndex if bone ordering differs, guaranteeing animations ALWAYS transfer 100%!
  const bindToBodySkeleton=(geo, mat, boneNames, origBones, origInvs, origBind)=>{{
    const bm=getBoneMap();
    const bSkelMesh=getBodySkinnedMesh();
    const sm=new THREE.SkinnedMesh(geo, mat);
    let shared=false, matchCount=0;
    if(bSkelMesh && bSkelMesh.skeleton){{
      const bBones=bSkelMesh.skeleton.bones;
      const bIdxMap=new Map();
      bBones.forEach((b,bi)=>bIdxMap.set((b.name||'').toLowerCase(), bi));
      const remap=new Int32Array(boneNames.length);
      let allMatched=true, needRemap=false;
      for(let i=0;i<boneNames.length;i++){{
        const nm=(boneNames[i]||'').toLowerCase();
        if(bIdxMap.has(nm)){{
          const ni=bIdxMap.get(nm);
          remap[i]=ni;
          matchCount++;
          if(ni!==i) needRemap=true;
        }} else {{
          remap[i]=-1;
          allMatched=false;
        }}
      }}
      if(allMatched && matchCount>0){{
        if(needRemap && geo.attributes.skinIndex){{
          const si=geo.attributes.skinIndex;
          const out=new Uint16Array(si.count*4);
          for(let v=0;v<si.count;v++){{
            const b=v*4;
            for(let k=0;k<4;k++){{
              const oldI=si.getComponent(v,k);
              out[b+k]=(oldI>=0 && oldI<remap.length && remap[oldI]>=0)?remap[oldI]:0;
            }}
          }}
          geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(out,4));
        }}
        sm.bindMode=THREE.AttachedBindMode;
        sm.bind(bSkelMesh.skeleton, bSkelMesh.bindMatrix.clone());
        sm.frustumCulled=false;
        shared=true;
      }}
    }}
    if(!shared){{
      const matched=boneNames.map((bn,bi)=>bm.get((bn||'').toLowerCase())||origBones[bi]);
      const matchedInvs=boneNames.map((bn,bi)=>{{
        if(bSkelMesh && bSkelMesh.skeleton){{
          const bi2=bSkelMesh.skeleton.bones.findIndex(b=>(b.name||'').toLowerCase()===(bn||'').toLowerCase());
          if(bi2>=0) return bSkelMesh.skeleton.boneInverses[bi2];
        }}
        return origInvs[bi];
      }});
      const skel=new THREE.Skeleton(matched, matchedInvs);
      sm.bindMode=THREE.AttachedBindMode;
      sm.bind(skel, origBind?origBind.clone():new THREE.Matrix4());
      sm.frustumCulled=false;
      matchCount=matched.filter(Boolean).length;
    }}
    // Sanity count: how many vertices have nonzero skin weight?
    let wVerts=0;
    const sw=geo.attributes.skinWeight;
    if(sw){{
      for(let v=0;v<sw.count;v++){{
        const s=sw.getX(v)+sw.getY(v)+sw.getZ(v)+sw.getW(v);
        if(s>1e-4) wVerts++;
      }}
    }}
    return {{sm, shared, matchCount, wVerts, bSkelMesh}};
  }};

  // Snapshot original 53-bone SkinnedMesh state so Unlock (🔓) -> Adjust -> Lock In (🔒) is 100% lossless!
  const relockSavedSkin=(it)=>{{
    if(!it || !it._savedSkin || !rootObj) return false;
    const sv=it._savedSkin;
    rootObj.updateMatrixWorld(true);
    it.obj.updateMatrixWorld(true);
    const rootInv=rootObj.matrixWorld.clone().invert();
    // Compute exact user adjustment delta (translation, rotation, scale) around the suit center in character-local rest space!
    const curObjPos=new THREE.Vector3(); it.obj.getWorldPosition(curObjPos);
    const startObjPos=sv.unlockPos.clone();
    const dPosW=curObjPos.clone().sub(startObjPos);
    const dPosL=dPosW.applyMatrix4(new THREE.Matrix4().extractRotation(rootInv));
    const hs=rootObj.scale.x||1; dPosL.divideScalar(Math.max(1e-4,hs));
    const uQuat=it.obj.quaternion.clone();
    const uScale=it.obj.scale.clone();
    const ctr=sv.ctrLocal.clone();
    // Compose transform around suit center: T(ctr + dPosL) * R(uQuat) * S(uScale) * T(-ctr)
    const mT1=new THREE.Matrix4().makeTranslation(-ctr.x,-ctr.y,-ctr.z);
    const mRS=new THREE.Matrix4().compose(new THREE.Vector3(0,0,0), uQuat, uScale);
    const mT2=new THREE.Matrix4().makeTranslation(ctr.x+dPosL.x, ctr.y+dPosL.y, ctr.z+dPosL.z);
    const deltaMat=new THREE.Matrix4().multiplyMatrices(mT2, mRS).multiply(mT1);
    const nrmMat=new THREE.Matrix3().getNormalMatrix(deltaMat);

    const bSkelMesh=getBodySkinnedMesh();
    const bParent=(bSkelMesh && bSkelMesh.parent)?bSkelMesh.parent:rootObj;
    const grp=new THREE.Group(); grp.name='att_'+it.name;
    grp.position.set(0,0,0); grp.rotation.set(0,0,0); grp.scale.set(1,1,1);
    const rebound=[];
    const tv=new THREE.Vector3();
    let totShared=0, totMatch=0, totWVerts=0;
    sv.parts.forEach(part=>{{
      const geo=part.geo.clone();
      const pos=geo.attributes.position;
      for(let i=0;i<pos.count;i++){{
        tv.fromBufferAttribute(pos,i).applyMatrix4(deltaMat);
        pos.setXYZ(i,tv.x,tv.y,tv.z);
      }}
      pos.needsUpdate=true;
      if(geo.attributes.normal){{
        const nrm=geo.attributes.normal;
        for(let i=0;i<nrm.count;i++){{
          tv.fromBufferAttribute(nrm,i).applyMatrix3(nrmMat).normalize();
          nrm.setXYZ(i,tv.x,tv.y,tv.z);
        }}
        nrm.needsUpdate=true;
      }} else {{
        geo.computeVertexNormals();
      }}
      const mat=Array.isArray(part.mat)?part.mat[0].clone():part.mat.clone();
      mat.side=THREE.DoubleSide; mat.depthWrite=true; mat.transparent=false; mat.needsUpdate=true;
      const res=bindToBodySkeleton(geo, mat, part.boneNames, part.origBones, part.boneInverses, part.bindMatrix);
      if(res.shared) totShared++;
      totMatch=Math.max(totMatch, res.matchCount);
      totWVerts+=res.wVerts;
      grp.add(res.sm);
      rebound.push(res.sm);
    }});
    if(gizmo.object===it.obj) gizmo.detach();
    if(it.socket && it.socket.parent) it.socket.parent.remove(it.socket);
    else if(it.obj && it.obj.parent) it.obj.parent.remove(it.obj);
    bParent.add(grp);
    it.obj=grp; it.socket=null; it.skinned=true; it.multiBone=true; it.bone='root';
    it.scale=1; it.x=0; it.y=0; it.z=0; it.rx=0; it.ry=0; it.rz=0;
    it.setVis=(v)=>{{grp.visible=v; rebound.forEach(m=>m.visible=v);}};
    it.remove=()=>{{unregisterItemCloth(it); if(grp.parent) grp.parent.remove(grp); if(it._url) URL.revokeObjectURL(it._url);}};
    // Update saved snapshot with the newly adjusted rest geometry & remapped skeleton so repeated 🔓 -> adjust -> 🔒 cycles are lossless!
    sv.parts.forEach((part,pi)=>{{
      const rm=rebound[pi];
      part.geo=rm.geometry.clone();
      part.mat=Array.isArray(rm.material)?rm.material[0].clone():rm.material.clone();
      part.boneNames=rm.skeleton.bones.map(b=>b.name||'');
      part.origBones=rm.skeleton.bones.slice();
      part.boneInverses=rm.skeleton.boneInverses.map(m=>m.clone());
      part.bindMatrix=rm.bindMatrix?rm.bindMatrix.clone():new THREE.Matrix4();
    }});
    registerItemMeshes(it, grp, true);
    if(it.clothKeys.length) selectGarmentFn(it.clothKeys[0], true, false);
    attBone.value='root'; syncSlidersFromObj(it);
    renderAttList();
    const nM=(it.clothKeys.length && clothMap.get(it.clothKeys[0])?.mesh?.morphTargetInfluences?.length)||0;
    const msg=`Locked ${{it.name}}: ${{totShared?'SHARED':'matched'}} ${{totMatch}} bones · ${{totWVerts.toLocaleString()}} weighted verts · ${{nM}} morphs`;
    if(mbStatus) mbStatus.textContent=msg;
    setStatus(msg);
    return true;
  }};

  // Convert a 53-bone skinned prop/helmet/suit into a centered moveable upright bone socket (lossless: saves skin for 🔒 Lock In!)
  const convertToSocket=(it, boneKey)=>{{
    if(!it || !it.skinned) return;
    const meshes=[];
    it.obj.traverse(c=>{{if(c.isMesh) meshes.push(c);}});
    if(!meshes.length) return;
    // Save exact rest geometry, weights, and skeleton so 🔒 Lock In restores 100% lossless 53-bone animation!
    const savedParts=[];
    const restBox=new THREE.Box3();
    meshes.forEach(sm=>{{
      if(sm.isSkinnedMesh && sm.skeleton){{
        const gClone=sm.geometry.clone();
        // Strip any previously transferred morphs before saving rest skin (fresh morphs are synced on re-lock!)
        if(gClone.morphAttributes && gClone.morphAttributes.position) delete gClone.morphAttributes.position;
        gClone.computeBoundingBox();
        if(gClone.boundingBox) restBox.union(gClone.boundingBox);
        savedParts.push({{
          geo:gClone,
          mat:Array.isArray(sm.material)?sm.material[0].clone():sm.material.clone(),
          boneNames:sm.skeleton.bones.map(b=>b.name||''),
          origBones:sm.skeleton.bones.slice(),
          boneInverses:sm.skeleton.boneInverses.map(m=>m.clone()),
          bindMatrix:sm.bindMatrix?sm.bindMatrix.clone():new THREE.Matrix4(),
        }});
      }}
    }});
    const restSz=new THREE.Vector3(), restCtr=new THREE.Vector3();
    restBox.getSize(restSz); restBox.getCenter(restCtr);
    const isFullSuit=(restSz.y>0.95 && restSz.y/Math.max(restSz.x,restSz.z,1e-4)>1.15);

    const rigidGrp=new THREE.Group(); rigidGrp.name='rigid_'+it.name;
    const box=new THREE.Box3();
    meshes.forEach(sm=>{{
      sm.updateMatrixWorld(true);
      const geo=sm.geometry.clone();
      const pos=geo.attributes.position;
      if(sm.isSkinnedMesh && sm.skeleton){{
        const tv=new THREE.Vector3();
        for(let i=0;i<pos.count;i++){{
          tv.fromBufferAttribute(pos,i);
          sm.applyBoneTransform(i, tv);
          tv.applyMatrix4(sm.matrixWorld);
          pos.setXYZ(i,tv.x,tv.y,tv.z);
        }}
        pos.needsUpdate=true;
        geo.deleteAttribute('skinIndex'); geo.deleteAttribute('skinWeight');
        geo.computeVertexNormals();
      }} else {{
        geo.applyMatrix4(sm.matrixWorld);
      }}
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
      rigidGrp.add(new THREE.Mesh(geo, sm.material));
    }});
    const ctr=new THREE.Vector3(); box.getCenter(ctr);
    rigidGrp.children.forEach(m=>{{m.geometry.translate(-ctr.x,-ctr.y,-ctr.z);}});
    // Keep full-body suits upright on 'root' (never tilt legs sideways on chest bone!)
    const tgtBone=boneKey || (/(sword|dagger|hammer|bow|sceptre|kalistick|claw)/i.test(it.name)?'hand_r':(/(helmet|hat|cap|casco|mask)/i.test(it.name)?'head':(isFullSuit?'root':'spine_03')));
    const sock=makeBoneSocket(tgtBone, it.name);
    sock.add(rigidGrp);
    // Align unlocked rigid mesh directly onto its live world center so zero jump on unlock!
    const sockW=new THREE.Vector3(); sock.getWorldPosition(sockW);
    rigidGrp.position.copy(ctr).sub(sockW);
    sock.updateMatrixWorld(true);
    const unlockPos=new THREE.Vector3(); rigidGrp.getWorldPosition(unlockPos);
    if(savedParts.length){{
      it._savedSkin={{parts:savedParts, ctrLocal:restCtr.clone(), unlockPos}};
    }}
    if(it.obj.parent) it.obj.parent.remove(it.obj);
    it.obj=rigidGrp; it.socket=sock; it.skinned=false; it.multiBone=false; it.bone=tgtBone;
    it.scale=1; it.x=rigidGrp.position.x; it.y=rigidGrp.position.y; it.z=rigidGrp.position.z; it.rx=0; it.ry=0; it.rz=0;
    it.setVis=(v)=>{{sock.visible=v; rigidGrp.visible=v;}};
    it.remove=()=>{{unregisterItemCloth(it); if(sock.parent) sock.parent.remove(sock); if(it._url) URL.revokeObjectURL(it._url);}};
    registerItemMeshes(it, rigidGrp, false);
    attBone.value=tgtBone; syncSlidersFromObj(it);
    if(gizmoMode!=='off'){{gizmo.setSpace('world'); gizmo.attach(rigidGrp);}}
    renderAttList();
    setStatus('Move mode: '+it.name+' ('+tgtBone+') — adjust with Gizmo, then click 🔒 Lock to animate!');
  }};
  const renderAttList=()=>{{
    if(!attListEl) return;
    attListEl.innerHTML='';
    if(attStatus){{
      const anyUnlocked=attList.some(x=>!x.skinned && x._savedSkin);
      attStatus.textContent=attList.length?(anyUnlocked?'Adjust with Gizmo, then click 🔒 Lock to animate!':`${{attList.length}} attached — 🔒 Rigged & animating (🎨 Edit · Move to nudge)`):'No external assets attached';
    }}
    attList.forEach((it, idx)=>{{
      const row=document.createElement('div');
      row.style.cssText='display:flex;align-items:center;gap:3px;padding:3px 5px;border-radius:6px;background:'+(idx===selAttIdx?'rgba(94,234,212,.14)':'rgba(15,23,34,.7)')+';border:1px solid '+(idx===selAttIdx?'#5eead4':'rgba(120,148,180,.18)');
      const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=Boolean(it.visible);
      cb.onchange=()=>{{it.visible=cb.checked; it.setVis(it.visible); if(!it.visible && gizmo.object===it.obj) gizmo.detach(); setStatus((it.visible?'Shown: ':'Hidden: ')+it.name);}};
      const nb=document.createElement('button'); nb.style.cssText='flex:1;text-align:left;background:transparent;border:none;padding:1px 3px;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:'+(it.skinned?'#a7f3d0':'#fde68a');
      nb.textContent=(it.skinned?'🔒 ':'↗ ')+it.name;
      nb.title=it.skinned?'Currently RIGGED & animating on the 53-bone skeleton':'Unlocked in Move/Gizmo mode — click 🔒 Lock to animate again!';
      nb.onclick=()=>{{selAttIdx=idx; attBone.value=it.bone||'root'; attS.value=it.scale; attX.value=it.x; attY.value=it.y; attZ.value=it.z; if(attRX) attRX.value=it.rx||0; attRY.value=it.ry||0; if(attRZ) attRZ.value=it.rz||0; if(gizmoMode!=='off' && !it.skinned){{gizmo.setSpace('world'); gizmo.attach(it.obj);}} else gizmo.detach(); renderAttList();}};
      row.append(cb,nb);
      if(it.clothKeys && it.clothKeys.length){{
        const eb=document.createElement('button'); eb.textContent='🎨'; eb.title='Edit color, finish, thickness, cutouts & tears in Surface & FX'; eb.style.cssText='padding:1px 4px;font-size:9.5px;background:#1f2937;border-color:#7ef0be';
        eb.onclick=()=>{{selAttIdx=idx; selectGarmentFn(it.clothKeys[0], true, true); setStatus('Editing wearable: '+it.name);}};
        row.appendChild(eb);
      }}
      if(it.skinned){{
        const ub=document.createElement('button'); ub.textContent='Move'; ub.title='Temporarily detach from animation to Move/Rotate/Scale with Gizmo'; ub.style.cssText='padding:1px 5px;font-size:9px;background:#1e3a5f;border-color:#60a5fa;color:#dbeafe';
        ub.onclick=()=>{{selAttIdx=idx; convertToSocket(it, attBone.value!=='root'?attBone.value:'');}};
        row.appendChild(ub);
      }} else if(it._savedSkin){{
        const lb=document.createElement('button'); lb.textContent='🔒 Lock'; lb.title='Lock back onto the 53-bone animated skeleton!'; lb.style.cssText='padding:1px 5px;font-size:9px;background:#134e4a;border-color:#5eead4;color:#ccfbf1;font-weight:600';
        lb.onclick=()=>{{selAttIdx=idx; relockSavedSkin(it);}};
        row.appendChild(lb);
      }}
      const del=document.createElement('button'); del.textContent='×'; del.title='Remove asset'; del.style.cssText='padding:1px 6px;font-size:11px;background:#4d1e2f;border-color:#f472b6';
      del.onclick=()=>{{if(gizmo.object===it.obj) gizmo.detach(); it.remove(); attList.splice(idx,1); if(selAttIdx>=attList.length) selAttIdx=attList.length-1; renderAttList(); setStatus('Removed: '+it.name);}};
      row.appendChild(del); attListEl.appendChild(row);
    }});
    // Keep Multi-Bone button label clear: Lock In when selected item has saved 53-bone skin!
    if(btnMbBind){{
      const selIt=(selAttIdx>=0 && attList[selAttIdx])?attList[selAttIdx]:null;
      btnMbBind.textContent=(selIt && !selIt.skinned && selIt._savedSkin)?'🔒 Lock In to 53-Bone Rig':'Bind Multi-Bone Live';
    }}
  }};
  const syncLastAtt=()=>{{
    if(selAttIdx<0 || selAttIdx>=attList.length) return;
    const item=attList[selAttIdx];
    const nextBone=attBone.value;
    item.scale=+attS.value; item.x=+attX.value; item.y=+attY.value; item.z=+attZ.value;
    item.rx=attRX?+attRX.value:0; item.ry=+attRY.value; item.rz=attRZ?+attRZ.value:0;
    if(item.skinned && nextBone!==item.bone && nextBone!=='root'){{
      convertToSocket(item, nextBone);
      return;
    }}
    if(!item.skinned && nextBone!==item.bone){{
      const oldSock=item.socket;
      const newSock=makeBoneSocket(nextBone, item.name);
      newSock.add(item.obj);
      if(oldSock && oldSock.parent) oldSock.parent.remove(oldSock);
      item.socket=newSock; item.bone=nextBone;
      item.remove=()=>{{unregisterItemCloth(item); if(newSock.parent) newSock.parent.remove(newSock); if(item._url) URL.revokeObjectURL(item._url);}};
      item.setVis=(v)=>{{newSock.visible=v; item.obj.visible=v;}};
      item.obj.position.set(0,0,0);
      syncSlidersFromObj(item);
      setStatus('Moved '+item.name+' to upright '+nextBone+' socket');
      return;
    }}
    item.obj.scale.set(item.scale,item.scale,item.scale);
    item.obj.position.set(item.x,item.y,item.z);
    item.obj.rotation.set(item.rx*Math.PI/180,item.ry*Math.PI/180,item.rz*Math.PI/180);
  }};
  [attBone,attS,attX,attY,attZ,attRX,attRY,attRZ].forEach(el=>{{if(el){{el.addEventListener('input',syncLastAtt); el.addEventListener('change',syncLastAtt);}}}});
  const attSnap=document.getElementById('att-snap');
  if(attSnap) attSnap.onclick=()=>{{
    if(selAttIdx<0 || !attList[selAttIdx]) return;
    const it=attList[selAttIdx];
    if(it.skinned){{convertToSocket(it, attBone.value); return;}}
    const oldSock=it.socket;
    const newSock=makeBoneSocket(attBone.value, it.name);
    newSock.add(it.obj);
    if(oldSock && oldSock.parent) oldSock.parent.remove(oldSock);
    it.socket=newSock; it.bone=attBone.value;
    it.remove=()=>{{unregisterItemCloth(it); if(newSock.parent) newSock.parent.remove(newSock); if(it._url) URL.revokeObjectURL(it._url);}};
    it.setVis=(v)=>{{newSock.visible=v; it.obj.visible=v;}};
    it.obj.position.set(0,0,0); it.obj.rotation.set(0,0,0);
    syncSlidersFromObj(it);
    setStatus('Snapped '+it.name+' upright onto '+attBone.value);
  }};
  const attRst=document.getElementById('att-reset'), attClr=document.getElementById('att-clear');
  if(attRst) attRst.onclick=()=>{{attS.value=1;attX.value=0;attY.value=0;attZ.value=0;if(attRX)attRX.value=0;attRY.value=0;if(attRZ)attRZ.value=0;syncLastAtt();}};
  if(attClr) attClr.onclick=()=>{{gizmo.detach(); attList.forEach(it=>it.remove()); attList.length=0; selAttIdx=-1; renderAttList(); setStatus('Detached all external assets');}};

  const registerAttachedScene=(label, gltfScene, boneHint, url, meta)=>{{
    const bm=getBoneMap();
    const rebound=[];
    const srcSkinned=[];
    gltfScene.traverse(c=>{{if(c.isSkinnedMesh && c.skeleton) srcSkinned.push(c);}});
    if(srcSkinned.length && bm.size && rootObj){{
      rootObj.updateMatrixWorld(true);
      const bSkelMesh=getBodySkinnedMesh();
      const bParent=(bSkelMesh && bSkelMesh.parent)?bSkelMesh.parent:rootObj;
      const grp=new THREE.Group(); grp.name='att_'+label;
      grp.position.set(0,0,0); grp.rotation.set(0,0,0); grp.scale.set(1,1,1);
      srcSkinned.forEach(sm=>{{
        const mat=Array.isArray(sm.material)?sm.material[0].clone():sm.material.clone();
        mat.side=THREE.DoubleSide; mat.depthWrite=true; mat.transparent=false; mat.needsUpdate=true;
        const gClone=sm.geometry.clone();
        // Gentle +4.5mm rest-normal clearance on full-body suits so skin never pokes through thighs/chest!
        gClone.computeBoundingBox();
        const gSz=new THREE.Vector3(); if(gClone.boundingBox) gClone.boundingBox.getSize(gSz);
        const isSuitGeo=(gSz.y>0.95 && gSz.y/Math.max(gSz.x,gSz.z,1e-4)>1.15);
        if(isSuitGeo && gClone.attributes.position && gClone.attributes.normal){{
          const pa=gClone.attributes.position, na=gClone.attributes.normal;
          for(let vi=0;vi<pa.count;vi++){{
            pa.setXYZ(vi, pa.getX(vi)+na.getX(vi)*0.0045, pa.getY(vi)+na.getY(vi)*0.0045, pa.getZ(vi)+na.getZ(vi)*0.0045);
          }}
          pa.needsUpdate=true;
        }}
        const bNames=sm.skeleton.bones.map(b=>b.name||'');
        const res=bindToBodySkeleton(gClone, mat, bNames, sm.skeleton.bones, sm.skeleton.boneInverses, sm.bindMatrix);
        grp.add(res.sm);
        rebound.push(res.sm);
        // Optional auto-hide base outfit when equipping a full-body suit (prevents z-fighting w/ Casual shirt & pants!)
        const soloEl=document.getElementById('att-solo');
        if(isSuitGeo && soloEl && soloEl.checked){{
          const nBtn=document.getElementById(isMaleRig?'out-m-naked':'out-naked');
          if(nBtn) nBtn.click();
        }}
      }});
      bParent.add(grp);
      const item={{name:label,obj:grp,socket:null,skinned:true,multiBone:false,clothKeys:[],_url:url,_meta:meta||{{}},visible:true,bone:'root',scale:1,x:0,y:0,z:0,rx:0,ry:0,rz:0,
        setVis:(v)=>{{grp.visible=v; rebound.forEach(m=>m.visible=v);}},
        remove:()=>{{unregisterItemCloth(item); if(grp.parent) grp.parent.remove(grp); if(url) URL.revokeObjectURL(url);}},
      }};
      registerItemMeshes(item, grp, true);
      attList.push(item); selAttIdx=attList.length-1;
      if(item.clothKeys.length) selectGarmentFn(item.clothKeys[0], true, false);
      attBone.value='root'; attS.value=1; attX.value=0; attY.value=0; attZ.value=0; if(attRX)attRX.value=0; attRY.value=0; if(attRZ)attRZ.value=0;
      renderAttList();
      return item;
    }}
    const tgtBone=boneHint||'root';
    const box=new THREE.Box3().setFromObject(gltfScene);
    const sz=new THREE.Vector3(), ctr=new THREE.Vector3();
    box.getSize(sz); box.getCenter(ctr);
    const maxDim=Math.max(sz.x,sz.y,sz.z,1e-4);
    const isTallSuit=(tgtBone==='root' && sz.y/Math.max(sz.x,sz.z,1e-4)>1.3);
    const want=(tgtBone==='head'?0.28:(isTallSuit?1.42:(tgtBone==='root'?1.10:0.62)));
    const nsc=want/maxDim;
    const pivot=new THREE.Group(); pivot.name='piv_'+label;
    gltfScene.scale.setScalar(nsc);
    gltfScene.position.set(-ctr.x*nsc,-ctr.y*nsc+(isTallSuit?0.78:0),-ctr.z*nsc);
    pivot.add(gltfScene);
    const sock=makeBoneSocket(tgtBone, label);
    sock.add(pivot);
    const item={{name:label,obj:pivot,socket:sock,skinned:false,multiBone:false,clothKeys:[],_url:url,_meta:meta||{{}},visible:true,bone:tgtBone,scale:1,x:0,y:0,z:0,rx:0,ry:0,rz:0,
      setVis:(v)=>{{sock.visible=v; pivot.visible=v;}},
      remove:()=>{{unregisterItemCloth(item); if(sock.parent) sock.parent.remove(sock); if(url) URL.revokeObjectURL(url);}},
    }};
    registerItemMeshes(item, pivot, false);
    attList.push(item); selAttIdx=attList.length-1;
    attBone.value=tgtBone; attS.value=1; attX.value=0; attY.value=0; attZ.value=0; if(attRX)attRX.value=0; attRY.value=0; if(attRZ)attRZ.value=0;
    if(gizmoMode!=='off'){{gizmo.setSpace('world'); gizmo.attach(pivot);}}
    renderAttList();
    return item;
  }};

  // Verified anatomical 15-bone Finger Grip pose (per-finger flexion axis + thumb opposition toward middle knuckle!)
  // Matches Blender exact fingertip->palm calibration (open 12cm, relax 10.5cm, sword 1-3.3cm, fist 2-3.9cm, point index 12cm)!
  const GRIP_PROFILES={{
    open: {{index:[-22,-24,-14],middle:[-26,-28,-16],ring:[-30,-30,-18],pinky:[-32,-32,-20],thumb:[-20,-18,-10]}},
    relax:{{index:[0,0,0],middle:[0,0,0],ring:[0,0,0],pinky:[0,0,0],thumb:[0,0,0]}},
    sword:{{index:[52,62,38],middle:[58,68,42],ring:[62,72,46],pinky:[66,76,48],thumb:[36,38,24]}},
    fist: {{index:[70,82,54],middle:[74,86,58],ring:[78,88,62],pinky:[80,90,64],thumb:[48,46,32]}},
    point:{{index:[-20,-22,-12],middle:[74,86,58],ring:[78,88,62],pinky:[80,90,64],thumb:[44,44,30]}},
  }};
  const gripState={{r:{{mode:'relax',amt:0}},l:{{mode:'relax',amt:0}}}};
  const _gH=new THREE.Vector3(), _gI=new THREE.Vector3(), _gP=new THREE.Vector3(), _gM=new THREE.Vector3();
  const _gFwd=new THREE.Vector3(), _gAcr=new THREE.Vector3(), _gPalm=new THREE.Vector3();
  const _gAx=new THREE.Vector3(), _gTgt=new THREE.Vector3(), _gDir=new THREE.Vector3(), _gTo=new THREE.Vector3(), _gC1=new THREE.Vector3(), _gC2=new THREE.Vector3(), _gLoc=new THREE.Vector3();
  const _gQ=new THREE.Quaternion(), _gInv=new THREE.Quaternion(), _gBaseQ=new Map(), _gAfterQ=new Map();
  const _qNear=(a,b)=>Math.abs(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w)>0.999999;
  window.__applyHandGrips=()=>{{
    if(!rootObj) return;
    const bm=getBoneMap();
    if(!bm.size) return;
    ['r','l'].forEach(side=>{{
      const st=gripState[side];
      const useProfile=(st.mode && st.mode!=='custom' && GRIP_PROFILES[st.mode])?GRIP_PROFILES[st.mode]:null;
      const hb=bm.get('hand_'+side), i1=bm.get('index_01_'+side), m1=bm.get('middle_01_'+side), p1=bm.get('pinky_01_'+side);
      if(!hb || !i1 || !m1 || !p1) return;
      // Bulletproof spin-proof restore: ONLY update base pose when mixer ACTUALLY wrote a new quaternion!
      ['index','middle','ring','pinky','thumb'].forEach(fn=>{{
        ['01','02','03'].forEach(seg=>{{
          const pb=bm.get(`${{fn}}_${{seg}}_${{side}}`); if(!pb) return;
          const lastAfter=_gAfterQ.get(pb.uuid);
          if(lastAfter && _qNear(pb.quaternion, lastAfter)) pb.quaternion.copy(_gBaseQ.get(pb.uuid));
          else _gBaseQ.set(pb.uuid, pb.quaternion.clone());
          _gAfterQ.set(pb.uuid, pb.quaternion.clone());
        }});
      }});
      if(st.mode==='relax' || (!useProfile && Math.abs(st.amt)<0.005)) return;
      rootObj.updateMatrixWorld(true);
      hb.getWorldPosition(_gH); i1.getWorldPosition(_gI); m1.getWorldPosition(_gM); p1.getWorldPosition(_gP);
      _gFwd.subVectors(_gI,_gH).normalize();
      _gAcr.subVectors(_gP,_gI).normalize();
      _gPalm.crossVectors(_gFwd,_gAcr).normalize();
      if(side==='l') _gPalm.negate();
      _gAx.crossVectors(_gFwd,_gPalm).normalize();
      // Thumb opposes straight toward palmar side of middle knuckle!
      _gTgt.copy(_gM).addScaledVector(_gPalm, 0.025);
      const baseProf=useProfile||(st.amt<0?GRIP_PROFILES.open:GRIP_PROFILES.fist);
      const scaleAmt=useProfile?1.0:(st.amt<0?Math.min(1,-st.amt/0.2):st.amt);
      ['index','middle','ring','pinky','thumb'].forEach(fn=>{{
        const angs=baseProf[fn];
        const b01=bm.get(`${{fn}}_01_${{side}}`), b02=bm.get(`${{fn}}_02_${{side}}`), b03=bm.get(`${{fn}}_03_${{side}}`);
        if(!b01 || !b02 || !b03) return;
        // Per-finger anatomical curl axis = (finger bone direction) x palm_n!
        let fAx=_gAx.clone();
        if(fn!=='thumb'){{
          b01.getWorldPosition(_gC1); b02.getWorldPosition(_gC2);
          _gDir.subVectors(_gC2,_gC1).normalize();
          if(_gDir.lengthSq()>0.5) fAx.crossVectors(_gDir,_gPalm).normalize();
        }}
        ['01','02','03'].forEach((seg,si)=>{{
          const pb=bm.get(`${{fn}}_${{seg}}_${{side}}`);
          const pbNext=(si===0?b02:(si===1?b03:null));
          let axW=fAx;
          if(fn==='thumb'){{
            pb.getWorldPosition(_gC1);
            if(pbNext) pbNext.getWorldPosition(_gC2);
            else _gC2.copy(_gC1).add(_gDir);
            _gDir.subVectors(_gC2,_gC1).normalize();
            _gTo.subVectors(_gTgt,_gC1).normalize();
            _gC1.crossVectors(_gDir,_gTo);
            axW=(_gC1.length()>1e-4)?_gC1.normalize():_gAx;
          }}
          pb.getWorldQuaternion(_gInv).invert();
          _gLoc.copy(axW).applyQuaternion(_gInv).normalize();
          const rad=(angs[si]*scaleAmt)*Math.PI/180;
          _gQ.setFromAxisAngle(_gLoc, rad);
          pb.quaternion.multiply(_gQ).normalize();
          _gAfterQ.set(pb.uuid, pb.quaternion.clone());
          pb.updateMatrixWorld(true);
        }});
      }});
    }});
  }};
  const wireGripUI=(side, sliderId, rowId, dataAttr)=>{{
    const sl=document.getElementById(sliderId), row=document.getElementById(rowId);
    const mark=(m)=>{{if(row) row.querySelectorAll('button').forEach(b=>b.classList.toggle('out-on',b.dataset[dataAttr]===m));}};
    if(sl) sl.addEventListener('input',e=>{{gripState[side].amt=+e.target.value; gripState[side].mode=gripState[side].amt>0.02?'custom':(gripState[side].amt<-0.02?'open':'relax'); mark(gripState[side].mode);}});
    if(row) row.querySelectorAll('button').forEach(b=>b.onclick=()=>{{
      const m=b.dataset[dataAttr]; gripState[side].mode=m;
      const v=m==='open'?-0.2:(m==='relax'?0.0:(m==='sword'?0.78:(m==='fist'?1.0:0.9)));
      gripState[side].amt=v; if(sl) sl.value=v; mark(m);
      setStatus((side==='r'?'Right':'Left')+' Hand: '+m);
    }});
  }};
  wireGripUI('r','grip-r','grip-r-presets','gr');
  wireGripUI('l','grip-l','grip-l-presets','gl');
  const btnGRst=document.getElementById('btn-grip-reset');
  if(btnGRst) btnGRst.onclick=()=>{{
    const r0=document.querySelector('#grip-r-presets button[data-gr="relax"]'); if(r0) r0.click();
    const l0=document.querySelector('#grip-l-presets button[data-gl="relax"]'); if(l0) l0.click();
    setStatus('Both hands relaxed');
  }};
  // Live style snapshot per garment (so presets remember independent colors/finishes/patterns/FX for every mesh!)
  const garmentStyleState=new Map();
  const captureCurrentStyleUI=(fxOverride)=>{{
    return {{
      col:document.getElementById('fab-col')?.value||'#ffffff',
      tint:+(document.getElementById('fab-tint')?.value||0),
      rough:+(document.getElementById('fab-rough')?.value||0.45),
      metal:+(document.getElementById('fab-metal')?.value||0.08),
      thick:+(document.getElementById('fab-thick')?.value||0),
      fabric:document.getElementById('fab-sel')?.value||'original',
      fxMode:fxOverride||'normal',
      fxOp:+(document.getElementById('fx-op')?.value||0.58),
      fxCoat:+(document.getElementById('fx-coat')?.value||1.0),
      fxGlow:+(document.getElementById('fx-glow')?.value||0.2),
      fxXray:Boolean(document.getElementById('fx-xray')?.checked),
      pat:document.getElementById('pat-sel')?.value||'none',
      patColOn:Boolean(document.getElementById('pat-col-on')?.checked),
      patCol:document.getElementById('pat-col')?.value||'#000000',
      patSx:+(document.getElementById('pat-sx')?.value||18),
      patSy:+(document.getElementById('pat-sy')?.value||18),
      patOx:+(document.getElementById('pat-ox')?.value||0),
      patOy:+(document.getElementById('pat-oy')?.value||0),
      patRot:+(document.getElementById('pat-rot')?.value||0),
      patLw:+(document.getElementById('pat-lw')?.value||0.2),
      patOpen:+(document.getElementById('pat-open')?.value||0.6),
      patCut:+(document.getElementById('pat-cut')?.value||0.5),
      patInv:Boolean(document.getElementById('pat-inv')?.checked),
    }};
  }};
  const applyStyleSnapshot=(key, st)=>{{
    if(!key || !st || !clothMap.has(key)) return;
    selectGarmentFn(key, false, false);
    const setV=(id,v)=>{{const el=document.getElementById(id); if(el && v!==undefined){{if(el.type==='checkbox') el.checked=Boolean(v); else el.value=String(v);}}}};
    setV('fab-col',st.col); setV('fab-tint',st.tint); setV('fab-rough',st.rough); setV('fab-metal',st.metal); setV('fab-thick',st.thick);
    setV('fab-sel',st.fabric||'original');
    setV('fx-op',st.fxOp); setV('fx-coat',st.fxCoat); setV('fx-glow',st.fxGlow); setV('fx-xray',st.fxXray);
    setV('pat-sel',st.pat||'none'); setV('pat-col-on',st.patColOn); setV('pat-col',st.patCol);
    setV('pat-sx',st.patSx); setV('pat-sy',st.patSy); setV('pat-ox',st.patOx); setV('pat-oy',st.patOy);
    setV('pat-rot',st.patRot); setV('pat-lw',st.patLw); setV('pat-open',st.patOpen); setV('pat-cut',st.patCut); setV('pat-inv',st.patInv);
    applyGarmentStyle();
    if(st.fxMode && st.fxMode!=='normal') applyCharacterFX(st.fxMode);
    garmentStyleState.set(key, Object.assign({{}}, st));
  }};
  window.__recordGarmentStyle=(key, fxM)=>{{
    if(key && clothMap.has(key)) garmentStyleState.set(key, captureCurrentStyleUI(fxM||'normal'));
  }};

  const buildPresetPayload=()=>{{
    const bodyVals={{}}, faceVals={{}}, layerVis={{}}, gStyles={{}};
    Object.entries(bodySliderMap).forEach(([k,el])=>{{bodyVals[k]=+el.value;}});
    Object.entries(fSliders||{{}}).forEach(([k,el])=>{{faceVals[k]=+el.value;}});
    layerMeshes.forEach(m=>{{layerVis[m.name]=Boolean(m.visible);}});
    garmentStyleState.forEach((st,k)=>{{if(clothMap.has(k) && !String(k).startsWith('att_')) gStyles[k]=st;}});
    let curOutfit='';
    Object.entries(OUTFIT_RULES).forEach(([k,r])=>{{if(!curOutfit && layerMeshes.every(m=>m.visible===Boolean(r.fn(m.name)))) curOutfit=k;}});
    return {{
      version: 2,
      model: '{model_filename}',
      gender: isMaleRig?'male':'female',
      skin_tint: (document.getElementById('skin-col')?.value||'#ffffff'),
      eye_color: (document.getElementById('eye-col')?.value||''),
      hair: activeHairName,
      beard: activeBeardName,
      outfit: curOutfit,
      layer_vis: layerVis,
      lighting: (document.getElementById('sel-light')?.value||'studio'),
      backdrop: (document.getElementById('sel-bg')?.value||'slate'),
      hand_grip: {{r:gripState.r.mode, r_amt:gripState.r.amt, l:gripState.l.mode, l_amt:gripState.l.amt}},
      body: bodyVals,
      face: faceVals,
      garment_styles: gStyles,
      attached: attList.map(it=>{{
        const meta=it._meta||{{}};
        const st=(it.clothKeys && it.clothKeys.length)?(garmentStyleState.get(it.clothKeys[0])||null):null;
        return {{
          name:it.name, asset_id:meta.id||'', path:meta.path||'', kind:meta.kind||'', url:meta.url||'',
          bone_hint:meta.bone_hint||it.bone||'root', bone:it.bone||'root', skinned:Boolean(it.skinned),
          multiBone:Boolean(it.multiBone), visible:Boolean(it.visible),
          scale:it.scale, pos:[it.x,it.y,it.z], rot_deg:[it.rx||0,it.ry||0,it.rz||0],
          style:st,
        }};
      }}),
    }};
  }};
  window.__exportPresetJson=buildPresetPayload;

  const applyPresetPayload=async(p)=>{{
    if(!p || typeof p!=='object') return false;
    // 1. Body & Face sliders
    if(p.body) Object.entries(p.body).forEach(([k,v])=>{{const el=bodySliderMap[k]; if(el){{el.value=String(v); el.dispatchEvent(new Event('input'));}}}});
    if(p.face && fSliders) Object.entries(p.face).forEach(([k,v])=>{{const el=fSliders[k]; if(el){{el.value=String(v); el.dispatchEvent(new Event('input'));}}}});
    // 2. Skin tone & Eye color
    if(p.skin_tint){{const sc=document.getElementById('skin-col'); if(sc){{sc.value=p.skin_tint; sc.dispatchEvent(new Event('input'));}}}}
    if(p.eye_color){{const ec=document.getElementById('eye-col'); if(ec){{ec.value=p.eye_color; ec.dispatchEvent(new Event('input'));}}}}
    // 3. Hair & Beard
    if(p.hair && typeof setActiveHair==='function') setActiveHair(p.hair);
    if(p.beard!==undefined && typeof setActiveBeard==='function') setActiveBeard(p.beard);
    // 4. Lighting & Backdrop
    if(p.lighting){{const sl=document.getElementById('sel-light'); if(sl){{sl.value=p.lighting; sl.dispatchEvent(new Event('change'));}}}}
    if(p.backdrop){{const sb=document.getElementById('sel-bg'); if(sb){{sb.value=p.backdrop; sb.dispatchEvent(new Event('change'));}}}}
    // 5. Hand Grips
    if(p.hand_grip){{
      ['r','l'].forEach(sd=>{{
        const md=p.hand_grip[sd], am=p.hand_grip[sd+'_amt'];
        if(md && md!=='custom'){{
          const bt=document.querySelector(`#grip-${{sd}}-presets button[data-g${{sd}}="${{md}}"]`);
          if(bt) bt.click();
        }} else if(typeof am==='number'){{
          const sl=document.getElementById('grip-'+sd);
          if(sl){{sl.value=String(am); sl.dispatchEvent(new Event('input'));}}
        }}
      }});
    }}
    // 6. Outfit / Layer visibility
    if(p.outfit && OUTFIT_RULES[p.outfit]) applyOutfitKey(p.outfit);
    if(p.layer_vis){{
      layerMeshes.forEach((m,i)=>{{
        if(Object.prototype.hasOwnProperty.call(p.layer_vis, m.name)){{
          m.visible=Boolean(p.layer_vis[m.name]); cbs[i].checked=m.visible;
        }}
      }});
      syncOutfitUI();
    }}
    // 7. Per-garment Surface & FX styles
    if(p.garment_styles){{
      Object.entries(p.garment_styles).forEach(([k,st])=>applyStyleSnapshot(k, st));
    }}
    // 8. Re-load & restore live-attached suits/props!
    let restoredAtt=0;
    if(Array.isArray(p.attached) && p.attached.length){{
      if(attClr) attClr.click();
      for(const a of p.attached){{
        try{{
          let url=a.url||'';
          if(!url && a.path){{
            const res=await fetch('/assets/load',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{path:a.path,id:a.asset_id||a.name,kind:a.kind||'mhclo',gender:isMaleRig?'male':'female',bone_hint:a.bone_hint||a.bone||'root'}})}});
            const data=await res.json();
            if(data.ok) url=data.url;
          }}
          if(!url) continue;
          const g=await new Promise((ok,bad)=>new GLTFLoader().load(url, ok, undefined, bad));
          const it=registerAttachedScene(a.name||'asset', g.scene, a.bone_hint||a.bone||'root', '', {{id:a.asset_id||'',path:a.path||'',kind:a.kind||'',url,bone_hint:a.bone_hint||a.bone||'root'}});
          if(it){{
            if(a.visible===false){{it.visible=false; it.setVis(false);}}
            if(!a.skinned && it.skinned) convertToSocket(it, a.bone||'root');
            if(!it.skinned){{
              const [px,py,pz]=a.pos||[0,0,0], [rx,ry,rz]=a.rot_deg||[0,0,0];
              it.scale=a.scale||1; it.x=px; it.y=py; it.z=pz; it.rx=rx; it.ry=ry; it.rz=rz;
              it.obj.scale.setScalar(it.scale);
              it.obj.position.set(px,py,pz);
              it.obj.rotation.set(rx*Math.PI/180,ry*Math.PI/180,rz*Math.PI/180);
              syncSlidersFromObj(it);
            }}
            if(a.style && it.clothKeys && it.clothKeys.length) applyStyleSnapshot(it.clothKeys[0], a.style);
            restoredAtt++;
          }}
        }}catch(_e){{}}
      }}
      renderAttList();
    }}
    setStatus(`Imported preset${{restoredAtt?` (+${{restoredAtt}} live asset${{restoredAtt>1?'s':''}})`:''}}!`);
    return true;
  }};
  window.__importPresetJson=applyPresetPayload;

  const btnExp=document.getElementById('btn-export-preset');
  if(btnExp) btnExp.onclick=()=>{{
    const payload=buildPresetPayload();
    const blob=new Blob([JSON.stringify(payload,null,2)],{{type:'application/json'}});
    const a=document.createElement('a'); a.download='prometheus_preset.json'; a.href=URL.createObjectURL(blob); a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1500);
    setStatus(`Exported preset JSON (${{Object.keys(payload.garment_styles).length}} styles, ${{payload.attached.length}} attached)`);
  }};
  const btnImp=document.getElementById('btn-import-preset'), presetFile=document.getElementById('preset-file');
  if(btnImp && presetFile){{
    btnImp.onclick=()=>presetFile.click();
    presetFile.onchange=async(e)=>{{
      const f=e.target.files && e.target.files[0]; if(!f) return;
      try{{
        const parsed=JSON.parse(await f.text());
        await applyPresetPayload(parsed);
      }}catch(err){{
        setStatus('Import failed: '+err.message);
      }}finally{{presetFile.value='';}}
    }};
  }}

  // Game-ready Binary .glb Export straight from the browser (dressed character + attached suits/props + live materials!)
  const exportCharacterGlb=(downloadFile=true)=>new Promise((ok,bad)=>{{
    if(!rootObj){{bad(new Error('No character loaded')); return;}}
    setStatus('Exporting game-ready GLB…');
    rootObj.updateMatrixWorld(true);
    const targets=[rootObj];
    attList.forEach(it=>{{if(it.visible && it.socket && it.socket.parent) targets.push(it.socket);}});
    let visMeshes=0;
    targets.forEach(t=>t.traverse(o=>{{if(o.isMesh && o.visible) visMeshes++;}}));
    const exporter=new GLTFExporter();
    exporter.parse(targets, (buf)=>{{
      const blob=new Blob([buf],{{type:'model/gltf-binary'}});
      if(downloadFile){{
        const a=document.createElement('a');
        a.download='prometheus_character.glb';
        a.href=URL.createObjectURL(blob); a.click();
        setTimeout(()=>URL.revokeObjectURL(a.href), 2000);
      }}
      const mb=(blob.size/(1024*1024)).toFixed(1);
      setStatus(`Exported prometheus_character.glb (${{mb}} MB, ${{visMeshes}} visible meshes)`);
      ok({{bytes:blob.size, meshes:visMeshes}});
    }}, (err)=>{{
      setStatus('GLB export error: '+(err?.message||err));
      bad(err);
    }}, {{binary:true, onlyVisible:true, embedImages:true}});
  }});
  window.__exportCharacterGlb=exportCharacterGlb;
  const btnExpGlb=document.getElementById('btn-export-glb');
  if(btnExpGlb) btnExpGlb.onclick=()=>exportCharacterGlb(true).catch(()=>{{}});

  // Named Character Preset Library (persisted locally + real in-house 3D engine thumbnails!)
  const plName=document.getElementById('pl-name'), plSave=document.getElementById('btn-pl-save'), plList=document.getElementById('pl-list'), plStatus=document.getElementById('pl-status');
  async function refreshPresetLibrary(){{
    if(!plList) return;
    try{{
      const res=await fetch('/presets/list');
      if(!res.ok) return;
      const data=await res.json();
      const items=data.items||[];
      plList.innerHTML='';
      if(!items.length){{
        if(plStatus) plStatus.textContent='No saved presets yet — type a name and click Save!';
        return;
      }}
      if(plStatus) plStatus.textContent=`${{items.length}} saved preset${{items.length>1?'s':''}} (click to load live)`;
      items.forEach(it=>{{
        const wrap=document.createElement('div');
        wrap.style.cssText='position:relative;display:flex;flex-direction:column;padding:2px;border-radius:7px;background:rgba(15,23,34,.92);border:1px solid rgba(120,148,180,.24)';
        const btn=document.createElement('button');
        btn.style.cssText='display:flex;flex-direction:column;align-items:center;background:transparent;border:none;padding:1px;width:100%';
        btn.title='Load preset: '+it.name;
        if(it.thumb_url){{
          const im=document.createElement('img');
          im.src=it.thumb_url+'?t='+(it.mtime||0);
          im.style.cssText='width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:5px;background:#121924';
          btn.appendChild(im);
        }} else {{
          const ph=document.createElement('div');
          ph.style.cssText='width:100%;aspect-ratio:1/1;display:flex;align-items:center;justify-content:center;border-radius:5px;background:#121924;color:#7ef0be;font-size:16px';
          ph.textContent='★';
          btn.appendChild(ph);
        }}
        const lbl=document.createElement('span');
        lbl.textContent=it.name;
        lbl.style.cssText='font-size:9px;color:#dbe8f5;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:2px';
        btn.appendChild(lbl);
        btn.onclick=async()=>{{
          if(plStatus) plStatus.textContent='Loading '+it.name+'…';
          try{{
            const lr=await fetch('/presets/load',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:it.name}})}});
            const ld=await lr.json();
            if(!ld.ok) throw new Error(ld.error||'load failed');
            await applyPresetPayload(ld.preset);
            if(plName) plName.value=it.name;
            if(plStatus) plStatus.textContent='Loaded: '+it.name;
          }}catch(err){{if(plStatus) plStatus.textContent='Error: '+err.message;}}
        }};
        const del=document.createElement('button');
        del.textContent='×'; del.title='Delete preset';
        del.style.cssText='position:absolute;top:4px;right:4px;padding:0 4px;font-size:9px;background:rgba(77,30,47,.9);border-color:#f472b6;border-radius:4px';
        del.onclick=async(ev)=>{{
          ev.stopPropagation();
          await fetch('/presets/delete',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:it.name}})}});
          refreshPresetLibrary();
        }};
        wrap.append(btn,del); plList.appendChild(wrap);
      }});
    }}catch(_e){{}}
  }}
  if(plSave) plSave.onclick=async()=>{{
    const nm=(plName?.value||'').trim()||('preset_'+Math.floor(Date.now()/1000));
    plSave.disabled=true;
    if(plStatus) plStatus.textContent='Saving & rendering in-house 3D thumbnail…';
    try{{
      const payload=buildPresetPayload();
      const res=await fetch('/presets/save',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:nm,preset:payload}})}});
      const data=await res.json();
      if(!data.ok) throw new Error(data.error||'save failed');
      if(plStatus) plStatus.textContent=`Saved "${{data.name}}" (${{data.thumb?'w/ 3D thumb':'JSON'}})`;
      setStatus(`Saved preset "${{data.name}}" to local library`);
      refreshPresetLibrary();
    }}catch(err){{if(plStatus) plStatus.textContent='Error: '+err.message;}}
    finally{{plSave.disabled=false;}}
  }};
  refreshPresetLibrary();

  // Live In-House 3D Engine Check (4-view turnaround + QA audit straight from native EGL/CPU engine!)
  const engBtn=document.getElementById('btn-engine-check'), engModal=document.getElementById('eng-modal'), engImg=document.getElementById('eng-img'), engMeta=document.getElementById('eng-meta'), engAudit=document.getElementById('eng-audit'), engClose=document.getElementById('eng-close');
  if(engClose && engModal) engClose.onclick=()=>{{engModal.style.display='none';}};
  if(engModal) engModal.onclick=(ev)=>{{if(ev.target===engModal) engModal.style.display='none';}};
  if(engBtn) engBtn.onclick=async()=>{{
    engBtn.disabled=true;
    setStatus('Running in-house 3D engine check (GPU EGL / CPU)…');
    try{{
      const res=await fetch('/engine/check',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{preset:buildPresetPayload(),clip:'walk'}})}});
      const data=await res.json();
      if(!data.ok) throw new Error(data.error||'engine check failed');
      if(engImg) engImg.src=data.image_url+'?t='+Date.now();
      const gr=data.audit?.grade||'PASS';
      if(engMeta) engMeta.textContent=`${{data.backend}} · ${{data.elapsed_ms}}ms · ${{data.visible_meshes}} meshes · QA: ${{gr}}`;
      const iss=(data.audit?.issues||[]), wrn=(data.audit?.warnings||[]);
      if(engAudit) engAudit.textContent=`Grade: ${{gr}}  |  Bones: ${{data.audit?.joints||0}}  |  Morphs: ${{data.audit?.morph_targets||0}}  |  Issues: ${{iss.length?iss.join('; '):'none'}}  |  Warnings: ${{wrn.length?wrn.join('; '):'none'}}`;
      if(engModal) engModal.style.display='flex';
      setStatus(`In-house Engine Check (${{data.backend}}, ${{data.elapsed_ms}}ms): ${{gr}}`);
    }}catch(err){{
      setStatus('Engine Check error: '+err.message);
    }}finally{{engBtn.disabled=false;}}
  }};

  if(attFile) attFile.onchange=(e)=>{{
    const f=e.target.files && e.target.files[0]; if(!f) return;
    const url=URL.createObjectURL(f);
    new GLTFLoader().load(url,g=>{{
      registerAttachedScene(f.name, g.scene, attBone.value, url);
      setStatus('Attached asset: '+f.name);
    }},undefined,()=>setStatus('Failed to load '+f.name));
  }};

  // Live In-Web Asset Browser (real 256x256 PNG thumbnail cards + auto-rigged CC0 fitting!)
  const abQ=document.getElementById('ab-q'), abPack=document.getElementById('ab-pack'), abList=document.getElementById('ab-list'), abCount=document.getElementById('ab-count'), abStatus=document.getElementById('ab-status');
  let abItems=[];
  function mountGlbFromUrl(url, label, boneHint, meta){{
    new GLTFLoader().load(url,g=>{{
      const it=registerAttachedScene(label, g.scene, boneHint||'root', '', meta||{{url,bone_hint:boneHint||'root'}});
      if(abStatus) abStatus.textContent=`${{it.skinned?'Auto-fitted & animated: ':'Attached: '}}${{label}}`;
      setStatus((it.skinned?'Auto-fitted live: ':'Loaded live: ')+label);
    }},undefined,()=>{{if(abStatus) abStatus.textContent='Failed to load '+label;}});
  }}
  function renderAssetBrowser(){{
    if(!abList) return;
    const q=(abQ?.value||'').trim().toLowerCase(), pk=(abPack?.value||'');
    const hits=abItems.filter(it=>(!pk||it.pack===pk)&&(!q||it.label.toLowerCase().includes(q)||it.pack.toLowerCase().includes(q)||it.id.toLowerCase().includes(q)));
    if(abCount) abCount.textContent=`${{hits.length}} / ${{abItems.length}}`;
    abList.innerHTML='';
    hits.slice(0,120).forEach(it=>{{
      const card=document.createElement('button');
      card.style.cssText='display:flex;flex-direction:column;align-items:center;padding:3px;border-radius:7px;background:rgba(15,23,34,.92);border:1px solid rgba(120,148,180,.22);overflow:hidden;position:relative';
      card.title=`${{it.label}} (${{it.pack}}) — click to auto-fit & animate`;
      if(it.thumb_url){{
        const im=document.createElement('img');
        im.src=it.thumb_url; im.loading='lazy';
        im.style.cssText='width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:5px;background:#1a2433';
        card.appendChild(im);
      }} else {{
        const ph=document.createElement('div');
        ph.style.cssText='width:100%;aspect-ratio:1/1;display:flex;align-items:center;justify-content:center;border-radius:5px;background:#1a2433;font-size:18px;color:#7ef0be';
        ph.textContent=it.pack==='generated'?'✦':'◆';
        card.appendChild(ph);
      }}
      if(it.cached){{
        const bg=document.createElement('span');
        bg.textContent='⚡';
        bg.style.cssText='position:absolute;top:5px;right:5px;font-size:9px;background:rgba(15,23,34,.82);padding:0 3px;border-radius:4px;color:#7ef0be';
        card.appendChild(bg);
      }}
      const tx=document.createElement('span');
      tx.textContent=it.label;
      tx.style.cssText='width:100%;font-size:9px;color:#dbe8f5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px;text-align:center';
      card.appendChild(tx);
      card.onclick=async()=>{{
        if(abStatus) abStatus.textContent=`Auto-fitting ${{it.label}}…`+(it.kind==='mhclo'&&!it.cached?' (rigging via Blender ~3s)':'');
        try{{
          const res=await fetch('/assets/load',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{path:it.path,id:it.id,kind:it.kind,gender:isMaleRig?'male':'female',bone_hint:it.bone_hint}})}});
          const data=await res.json();
          if(!data.ok) throw new Error(data.error||'load failed');
          it.cached=true;
          mountGlbFromUrl(data.url, it.label, data.bone_hint||it.bone_hint, {{id:it.id,path:it.path,kind:it.kind,url:data.url,bone_hint:data.bone_hint||it.bone_hint}});
          renderAssetBrowser();
        }}catch(err){{
          if(abStatus) abStatus.textContent='Error: '+err.message;
        }}
      }};
      abList.appendChild(card);
    }});
  }}
  async function refreshAssetBrowser(){{
    try{{
      const res=await fetch('/assets/list');
      if(!res.ok) return;
      const data=await res.json();
      abItems=data.items||[];
      if(abPack){{
        const cur=abPack.value;
        const packs=Array.from(new Set(abItems.map(i=>i.pack))).sort();
        abPack.innerHTML='<option value="">All</option>'+packs.map(p=>`<option value="${{p}}">${{p}}</option>`).join('');
        abPack.value=cur;
      }}
      renderAssetBrowser();
    }}catch(_e){{}}
  }}
  if(abQ) abQ.addEventListener('input',renderAssetBrowser);
  if(abPack) abPack.addEventListener('change',renderAssetBrowser);
  refreshAssetBrowser();

  // Live Hunyuan3D Image -> GLB generator button!
  const genBtn=document.getElementById('btn-gen-3d'), genImg=document.getElementById('gen-img'), genNm=document.getElementById('gen-name'), genStp=document.getElementById('gen-steps'), genTex=document.getElementById('gen-tex'), genSt=document.getElementById('gen-status');
  if(genBtn) genBtn.onclick=async()=>{{
    const f=genImg && genImg.files && genImg.files[0];
    if(!f){{if(genSt) genSt.textContent='Pick a concept image first!'; return;}}
    genBtn.disabled=true;
    if(genSt) genSt.textContent='Running Hunyuan3D-2.1 on GPU (may take 30–120s)…';
    try{{
      const b64=await new Promise((ok,bad)=>{{const rd=new FileReader(); rd.onload=()=>ok(String(rd.result).split(',')[1]||''); rd.onerror=bad; rd.readAsDataURL(f);}});
      const genFit=document.getElementById('gen-fit'), genReg=document.getElementById('gen-region');
      const res=await fetch('/assets/generate',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{image_b64:b64,filename:f.name,name:(genNm?.value||'custom_prop'),steps:+(genStp?.value||20),texture:Boolean(genTex?.checked),fit_mode:(genFit?.value||'garment'),region:(genReg?.value||'full'),gender:isMaleRig?'male':'female'}})}});
      const data=await res.json();
      if(!data.ok) throw new Error(data.error||'generation failed');
      mountGlbFromUrl(data.url, data.label||genNm.value, 'root', {{id:genNm?.value||'custom_prop',url:data.url,kind:'glb',bone_hint:'root'}});
      if(genSt) genSt.textContent='Generated & attached live! Refreshing list…';
      refreshAssetBrowser();
    }}catch(err){{
      if(genSt) genSt.textContent='Error: '+err.message;
    }}finally{{genBtn.disabled=false;}}
  }};

  const keepBaseOrActiveHair=(n)=>isHairName(n)?(n===activeHairName):(isBeardName(n)?(Boolean(activeBeardName)&&n===activeBeardName):!isGarment(n));
  const isMaleRig=layerMeshes.some(m=>/^(boxers|compressionsuit|poloshirt|cargopants|woolpants|suit)$/i.test(m.name))||morphNames.has('hero_v_taper');

  // Mutually exclusive Outfit Presets (adapts automatically for Female vs Male studio characters!)
  const OUTFIT_RULES=isMaleRig?{{
    naked:{{btn:'out-m-naked',label:'Naked Base',primary:'',fn:n=>keepBaseOrActiveHair(n)}},
    boxers:{{btn:'out-m-boxers',label:'Boxers',primary:'Boxers',fn:n=>keepBaseOrActiveHair(n)||/^(boxers)$/i.test(n)}},
    compression:{{btn:'out-m-comp',label:'Compression',primary:'CompressionSuit',fn:n=>keepBaseOrActiveHair(n)||/^(compressionsuit|heroboots|male_boots|gloves)$/i.test(n)}},
    casual:{{btn:'out-m-casual',label:'Casual',primary:'PoloShirt',fn:n=>keepBaseOrActiveHair(n)||/^(poloshirt|male_polo_shirt|cargopants|cargo_pants|highsocks|ankleboots|boots_ankle_male)$/i.test(n)}},
    rugged:{{btn:'out-m-rugged',label:'Rugged',primary:'Sweater',fn:n=>keepBaseOrActiveHair(n)||/^(sweater|fisherman_sweater|woolpants|pants_wool|highsocks|ankleboots|boots_ankle_male|gloves)$/i.test(n)}},
    suit:{{btn:'out-m-suit',label:'Suit',primary:'Suit',fn:n=>keepBaseOrActiveHair(n)||/^(suit|jacket_tie_pants|male_suit|ankleboots|boots_ankle_male)$/i.test(n)}},
    all:{{btn:'out-m-all',label:'All Layers',primary:'',fn:n=>isHairName(n)?(n===activeHairName):(isBeardName(n)?(Boolean(activeBeardName)&&n===activeBeardName):true)}},
  }}:{{
    naked:{{btn:'out-naked',label:'Naked Base',primary:'',fn:n=>keepBaseOrActiveHair(n)}},
    lingerie:{{btn:'out-lingerie',label:'Lingerie',primary:'BraTop',fn:n=>keepBaseOrActiveHair(n)||/^(bratop|briefs|garterbelt|fishnetstockings|punkduck_french_lingerie|v0rt3x_stockings)/i.test(n)}},
    bodysuit:{{btn:'out-bodysuit',label:'Bodysuit',primary:'Bodysuit',fn:n=>keepBaseOrActiveHair(n)||/^(bodysuit|heroine_suit_1|heroboots|heroine_boots_1|gloves|hero-heroine_gloves_2)$/i.test(n)}},
    dress:{{btn:'out-dress',label:'Dress',primary:'Dress',fn:n=>keepBaseOrActiveHair(n)||/^(dress|dress_bodice_ruffle_skirt|highsocks|ankleboots|boots_ankle)$/i.test(n)}},
    glam:{{btn:'out-glam',label:'Glam',primary:'HalterTop',fn:n=>keepBaseOrActiveHair(n)||/^(haltertop|turtleneck_halter|miniskirt|mini_skirt_01|highsocks|ankleboots|boots_ankle|gloves|hero-heroine_gloves_2)$/i.test(n)}},
    all:{{btn:'out-all',label:'All Layers',primary:'',fn:n=>isHairName(n)?(n===activeHairName):(isBeardName(n)?(Boolean(activeBeardName)&&n===activeBeardName):true)}},
  }};
  if(isMaleRig){{
    const opRow=document.getElementById('out-presets');
    if(opRow){{
      opRow.innerHTML='';
      Object.entries(OUTFIT_RULES).forEach(([k,r])=>{{
        const b=document.createElement('button'); b.id=r.btn; b.textContent=r.label.replace(' Base','').replace(' Layers','');
        opRow.appendChild(b);
      }});
    }}
  }}
  if(activeHairName) setActiveHair(activeHairName);
  function syncOutfitUI(){{
    let matched='custom';
    Object.entries(OUTFIT_RULES).forEach(([k,r])=>{{
      const ok=layerMeshes.every(m=>m.visible===Boolean(r.fn(m.name)));
      const b=document.getElementById(r.btn); if(b) b.classList.toggle('out-on', ok && matched==='custom');
      if(ok && matched==='custom') matched=r.label;
    }});
    const badge=document.getElementById('out-badge'); if(badge) badge.textContent=(matched==='custom'?'Custom Mix':matched);
    const cur=fabSel.value;
    layerMeshes.forEach((m,i)=>{{
      const sel=(m.name===cur);
      layerRows[i].classList.toggle('layer-sel', sel);
      layerTags[i].textContent=sel?'Selected':'';
    }});
    attLayerRows.forEach((lr,k)=>{{
      const sel=(k===cur);
      lr.cb.checked=Boolean(lr.mesh.visible);
      lr.li.classList.toggle('layer-sel', sel);
      lr.tg.textContent=sel?'Selected':'';
    }});
  }}
  selectGarmentFn=(name, ensureVis, openTab)=>{{
    if(!clothMap.has(name)) return;
    fabSel.value=name;
    if(ensureVis){{
      layerMeshes.forEach((m,i)=>{{if(m.name===name && !m.visible){{m.visible=true; cbs[i].checked=true;}}}});
      const lr=attLayerRows.get(name);
      if(lr && !lr.mesh.visible){{lr.mesh.visible=true; lr.cb.checked=true;}}
    }}
    if(openTab){{
      const tb=document.querySelector('button[data-tab="layers"]');
      if(tb) tb.click();
    }}
    syncOutfitUI();
  }};
  function applyOutfitKey(key){{
    const r=OUTFIT_RULES[key]; if(!r) return;
    layerMeshes.forEach((m,i)=>{{const v=Boolean(r.fn(m.name)); m.visible=v; cbs[i].checked=v;}});
    const prim=r.primary && (clothMap.has(r.primary)?r.primary:(Array.from(clothMap.keys()).find(k=>k.toLowerCase().includes(r.primary.toLowerCase()))||''));
    if(prim) fabSel.value=prim;
    syncOutfitUI();
    setStatus(r.label+(prim?' — selected: '+prim:''));
  }}
  Object.keys(OUTFIT_RULES).forEach(k=>{{
    const b=document.getElementById(OUTFIT_RULES[k].btn);
    if(b) b.onclick=()=>applyOutfitKey(k);
  }});
  if(isMaleRig && layerMeshes.some(m=>/^casual$/i.test(m.name)||/^(poloshirt|cargopants)$/i.test(m.name))) applyOutfitKey('casual');
  else if(isMaleRig && layerMeshes.some(m=>/^compressionsuit$/i.test(m.name))) applyOutfitKey('compression');
  else if(layerMeshes.some(m=>/^(bodysuit|heroine_suit_1)$/i.test(m.name))) applyOutfitKey('bodysuit');
  else syncOutfitUI();

  const bBox=document.getElementById('body-sliders');
  const mkGroup=(box,title)=>{{const d=document.createElement('div'); d.style.cssText='font-size:9.5px;font-weight:700;color:#647c96;text-transform:uppercase;letter-spacing:.6px;margin:7px 0 3px;padding-top:4px;border-top:1px solid #1e2938'; d.textContent=title; box.appendChild(d);}};
  const hFmt=isMaleRig?(v)=>`${{Math.round(178+v*18)}} cm`:cmFmt;
  const charPill=document.getElementById('char-pill');
  if(charPill) charPill.textContent=`${{isMaleRig?'Male':'Female'}} • ${{morphNames.size}} morphs • ${{layerMeshes.length}} layers`;
  mkGroup(bBox,'Frame & Build');
  makeCleanSlider(bBox,'height','Height',0,-1,1,0.05,hFmt,v=>{{heightVal=v; const s=1+0.1*v; root.scale.set(s,s,s);}});
  if(morphNames.has('build_lean') && morphNames.has('build_full'))
    makeCleanSlider(bBox,'build','Build (Lean↔Full)',0,-1,1,0.04,pct,v=>{{setMorph('build_lean',Math.max(0,-v)); setMorph('build_full',Math.max(0,v));}});
  if(morphNames.has('muscle')) makeCleanSlider(bBox,'muscle','Muscle',0,0,1,0.04,pct,v=>setMorph('muscle',v));
  if(morphNames.has('glam_hourglass'))
    makeCleanSlider(bBox,'glam_hourglass','Hourglass Curve',0,0,1,0.04,pct,v=>setMorph('glam_hourglass',v));
  if(morphNames.has('hero_v_taper'))
    makeCleanSlider(bBox,'hero_v_taper','Hero V-Taper',0,0,1,0.04,pct,v=>setMorph('hero_v_taper',v));
  mkGroup(bBox,'Upper Body');
  if(morphNames.has('chest_flat') && morphNames.has('chest_full'))
    makeCleanSlider(bBox,'bust',isMaleRig?'Chest / Pecs':'Bust Size',0,-1,1,0.04,isMaleRig?pct:cupFmt,v=>{{chestVal=v; setMorph('chest_flat',Math.max(0,-v)); setMorph('chest_full',Math.max(0,v));}});
  if(morphNames.has('chest_soft') && morphNames.has('chest_firm'))
    makeCleanSlider(bBox,'bust_shape',isMaleRig?'Chest Tone (Soft↔Firm)':'Bust Shape (Soft↔Firm)',0,-1,1,0.04,pct,v=>{{firmVal=0.5+0.5*v; setMorph('chest_soft',Math.max(0,-v)); setMorph('chest_firm',Math.max(0,v));}});
  if(morphNames.has('shoulders')) makeCleanSlider(bBox,'shoulders','Shoulders',0,-1,1,0.04,pct,v=>setMorph('shoulders',v));
  if(morphNames.has('arms')) makeCleanSlider(bBox,'arms','Arms',0,-1,1,0.04,pct,v=>setMorph('arms',v));
  if(morphNames.has('waist_slim') && morphNames.has('waist_full'))
    makeCleanSlider(bBox,'waist','Waist (Slim↔Wide)',0,-1,1,0.04,pct,v=>{{setMorph('waist_slim',Math.max(0,-v)); setMorph('waist_full',Math.max(0,v));}});
  mkGroup(bBox,'Lower Body');
  for(const [k,lbl] of [['hips','Hips'],['glutes','Glutes'],['thighs','Thighs']])
    if(morphNames.has(k)) makeCleanSlider(bBox,k,lbl,0,-1,1,0.04,pct,v=>setMorph(k,v));
  if(morphNames.has('custom_fit')){{mkGroup(bBox,'Reference Wrap'); makeCleanSlider(bBox,'custom_fit','Custom Ref Fit',0,0,1,0.04,pct,v=>setMorph('custom_fit',v));}}
  const bpRow=document.getElementById('body-presets');
  const activePresets=isMaleRig?MALE_BODY_PRESETS:BODY_PRESETS;
  const markBP=(nm)=>bpRow.querySelectorAll('button').forEach(x=>x.classList.toggle('out-on',x.dataset.p===nm));
  const titleCase=(s)=>String(s).replace(/_/g,' ').replace(/\\b\\w/g,c=>c.toUpperCase());
  Object.entries(activePresets).forEach(([pn,pv])=>{{const b=document.createElement('button'); b.dataset.p=pn; b.textContent=titleCase(pn); b.onclick=()=>{{Object.entries(bodySliderMap).forEach(([k,inp])=>{{if(!['height','bust','bust_shape','build','waist','glam_hourglass','hero_v_taper','muscle','shoulders','hips','glutes','thighs','arms'].includes(k))return; const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}}); markBP(pn); setStatus('Body Preset: '+titleCase(pn));}}; bpRow.appendChild(b);}});
  markBP('default');
  const fxRst=document.getElementById('btn-fx-reset');
  if(fxRst) fxRst.onclick=()=>{{
    const fSel=document.getElementById('fab-sel'); if(fSel){{fSel.value='original'; fSel.dispatchEvent(new Event('change'));}}
    const fTint=document.getElementById('fab-tint'); if(fTint){{fTint.value=0; fTint.dispatchEvent(new Event('input'));}}
    const fThick=document.getElementById('fab-thick'); if(fThick){{fThick.value=0; fThick.dispatchEvent(new Event('input'));}}
    const pSel=document.getElementById('pat-sel'); if(pSel){{pSel.value='none'; pSel.dispatchEvent(new Event('change'));}}
    const nBtn=document.querySelector('#fx-modes button[data-fx="normal"]'); if(nBtn) nBtn.click();
    setStatus('Reset FX & surface to original');
  }};

  const fBox=document.getElementById('face-sliders'), fSliders={{}};
  // Live Iris-Only Eye Color generator (keeps sclera off-white, limbal ring sharp, pupil black, catchlight white!)
  const origEyeMaps=new WeakMap();
  let curIrisTex=null;
  function makeIrisTexture(hexStr){{
    const sz=512, cv=document.createElement('canvas'); cv.width=sz; cv.height=sz;
    const ctx=cv.getContext('2d'), img=ctx.createImageData(sz,sz), d=img.data;
    const clean=(hexStr||'#3b82f6').replace('#','');
    const num=parseInt(clean.length===3?clean.split('').map(c=>c+c).join(''):clean,16);
    const tr=((num>>16)&255)/255, tg=((num>>8)&255)/255, tb=(num&255)/255;
    for(let y=0;y<sz;y++){{
      const ny=(y/(sz-1))*2-1;
      for(let x=0;x<sz;x++){{
        const nx=(x/(sz-1))*2-1;
        const rr=Math.hypot(nx,ny);
        const ang=Math.atan2(ny,nx);
        // Sclera (warm off-white w/ subtle edge shadow)
        const scl=Math.max(0.74,Math.min(1.0,1.0-0.14*Math.max(0,Math.min(1,(rr-0.45)/0.55))));
        let r=scl*0.96, g=scl*0.93, b=scl*0.92;
        // Iris fibers (radial striations tinted strictly by target hex color)
        if(rr<0.38){{
          const fib=0.5+0.5*Math.sin(ang*38+Math.sin(ang*11)*1.4);
          const fib2=0.5+0.5*Math.cos(ang*63+rr*14);
          const irT=Math.max(0,Math.min(1,(rr-0.13)/0.23));
          const lit=0.68+0.44*(1-irT)+0.22*fib+0.10*fib2;
          const limb=Math.exp(-0.5*Math.pow((rr-0.35)/0.025,2));
          // Subtle inner amber/warm rim near pupil for realism
          const core=Math.exp(-0.5*Math.pow((rr-0.165)/0.032,2))*0.18;
          const irR=Math.min(1,tr*lit+core)*(1-0.78*limb);
          const irG=Math.min(1,tg*lit+core*0.72)*(1-0.78*limb);
          const irB=Math.min(1,tb*lit+core*0.35)*(1-0.78*limb);
          const inIris=Math.max(0,Math.min(1,1-(rr-0.355)/0.018));
          r=r*(1-inIris)+irR*inIris; g=g*(1-inIris)+irG*inIris; b=b*(1-inIris)+irB*inIris;
        }}
        // Crisp dark pupil
        const inPup=Math.max(0,Math.min(1,1-(rr-0.13)/0.016));
        r=r*(1-inPup)+0.02*inPup; g=g*(1-inPup)+0.02*inPup; b=b*(1-inPup)+0.03*inPup;
        // Glossy white corneal catchlight (upper-right)
        const hl=Math.exp(-0.5*((Math.pow(nx-0.10,2)+Math.pow(ny+0.12,2))/(0.040*0.040)))*0.92;
        const idx=(y*sz+x)*4;
        d[idx]=Math.round(Math.min(1,r+hl)*255);
        d[idx+1]=Math.round(Math.min(1,g+hl)*255);
        d[idx+2]=Math.round(Math.min(1,b+hl)*255);
        d[idx+3]=255;
      }}
    }}
    ctx.putImageData(img,0,0);
    const tex=new THREE.CanvasTexture(cv);
    tex.flipY=false;
    tex.colorSpace=THREE.SRGBColorSpace;
    tex.needsUpdate=true;
    return tex;
  }}
  function applyEyeColor(hexStr, label){{
    const eyeList=layerMeshes.filter(m=>/^eyes?$/i.test(m.name));
    if(!eyeList.length) return;
    if(!hexStr || hexStr.toLowerCase()==='#natural'){{
      eyeList.forEach(m=>{{
        const om=origEyeMaps.get(m);
        if(om!==undefined) m.material.map=om;
        m.material.color.set(0xffffff); m.material.needsUpdate=true;
      }});
      setStatus('Eyes: Natural');
      return;
    }}
    const prev=curIrisTex;
    curIrisTex=makeIrisTexture(hexStr);
    eyeList.forEach(m=>{{
      if(!origEyeMaps.has(m)) origEyeMaps.set(m,m.material.map||null);
      m.material.map=curIrisTex;
      m.material.color.set(0xffffff);
      m.material.needsUpdate=true;
    }});
    if(prev && prev.dispose) prev.dispose();
    setStatus('Eyes (Iris): '+(label||hexStr));
  }}
  const eSw=document.getElementById('eye-swatches');
  const eCol=document.getElementById('eye-col');
  if(eSw)[['#natural','Natural','#6898be'],['#3b82f6','Sapphire','#3b82f6'],['#10b981','Emerald','#10b981'],['#b45309','Amber','#b45309'],['#a855f7','Violet','#a855f7'],['#ef4444','Crimson','#ef4444'],['#94a3b8','Ice Grey','#94a3b8'],['#334155','Obsidian','#334155']].forEach(([c,nm,bg])=>{{
    const b=document.createElement('button'); b.className='swatch'; b.style.background=bg; b.title=nm;
    b.onclick=()=>{{if(eCol && c!=='#natural') eCol.value=c; applyEyeColor(c,nm);}};
    eSw.appendChild(b);
  }});
  if(eCol) eCol.addEventListener('input',e=>applyEyeColor(e.target.value,e.target.value));
  morphNames.forEach(k=>{{if(/(jaw|chin|cheek|nose|brow|eye_|lip_|face_)/i.test(k)) fSliders[k]=makeCleanSlider(fBox,k,k.replace(/_/g,' '),0,-1,1,0.04,pct,v=>setMorph(k,v));}});
  const fpRow=document.getElementById('face-presets');
  const markFP=(nm)=>fpRow.querySelectorAll('button').forEach(x=>x.classList.toggle('out-on',x.dataset.fp===nm));
  const FACE_LABELS={{default:'Default',sharp:'Sharp',soft:'Soft',heroic:'Heroic (GigaChad)',elf:'Elf',rugged:'Rugged'}};
  Object.entries(FACE_PRESETS).forEach(([pn,pv])=>{{const b=document.createElement('button'); b.dataset.fp=pn; b.textContent=FACE_LABELS[pn]||titleCase(pn); b.onclick=()=>{{Object.entries(fSliders).forEach(([k,inp])=>{{const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}}); markFP(pn); setStatus('Face Preset: '+(FACE_LABELS[pn]||pn));}}; fpRow.appendChild(b);}});
  markFP('default');
}});

let frames=0, ft=performance.now();
const boneWP=new THREE.Vector3(), bVel=new THREE.Vector3(), bAcc=new THREE.Vector3(), physBar=document.getElementById('phys-bar');
addEventListener('resize',()=>{{cam.aspect=innerWidth/innerHeight; cam.updateProjectionMatrix(); renderer.setSize(innerWidth,innerHeight);}});
(function loop(){{
  requestAnimationFrame(loop);
  const dt=Math.min(0.05, Math.max(0.004, clock.getDelta()));
  if(mixer) mixer.update(dt);
  if(window.__applyHandGrips) window.__applyHandGrips();
  if(window.__updateBoneSockets) window.__updateBoneSockets();
  if(shakeTimer>0 && rootObj){{shakeTimer=Math.max(0,shakeTimer-dt); rootObj.position.y=Math.sin(shakeTimer*28)*0.045; svY-=Math.cos(shakeTimer*28)*0.55;}}
  else if(rootObj) rootObj.position.y*=0.85;
  // Live jelly/water wobble driven by user Wobble Amp & Speed sliders!
  if(rootObj){{
    const hs=1+0.1*heightVal;
    const anyGel=Array.from(meshFxMap.values()).includes('gel'), anyWat=Array.from(meshFxMap.values()).includes('water');
    const wa=+document.getElementById('fx-wob').value, ws=+document.getElementById('fx-wspd').value;
    if(anyGel && wa>0.001){{const t=performance.now()*0.001*ws; rootObj.scale.set(hs*(1+Math.sin(t*1.9)*wa),hs*(1-Math.sin(t*1.9)*wa*0.88),hs*(1+Math.cos(t*1.9)*wa));}}
    else if(anyWat && wa>0.001){{const t=performance.now()*0.001*ws*0.65; rootObj.scale.set(hs*(1+Math.sin(t)*wa*0.35),hs*(1+Math.cos(t*1.3)*wa*0.35),hs*(1+Math.sin(t*0.9)*wa*0.35));}}
  }}
  if(chestBone && physicsAmt>0.01){{
    chestBone.getWorldPosition(boneWP);
    if(prevBPos===null) prevBPos=boneWP.clone();
    bVel.subVectors(boneWP,prevBPos).divideScalar(dt).clampLength(0,6);
    bAcc.subVectors(bVel,prevBVel).divideScalar(dt).clampLength(0,32);
    prevBPos.copy(boneWP); prevBVel.copy(bVel);
    const fullness=Math.max(0.22,0.50+0.65*chestVal), k=48+52*firmVal, damp=2.8+4.0*firmVal;
    svY+=(-k*spY-damp*svY-0.52*bAcc.y*physicsAmt*fullness)*dt;
    svX+=(-k*0.85*spX-damp*svX-0.30*bAcc.x*physicsAmt*fullness)*dt;
    svZ+=(-k*0.85*spZ-damp*svZ-0.30*bAcc.z*physicsAmt*fullness)*dt;
    spY=Math.max(-1,Math.min(1,spY+svY*dt)); spX=Math.max(-1,Math.min(1,spX+svX*dt)); spZ=Math.max(-1,Math.min(1,spZ+svZ*dt));
    const bVal=Math.max(-1,Math.min(1,spY+0.35*spZ)); setMorph('chest_bounce',bVal);
    if(frames%4===0) physBar.textContent=`acc_y: ${{bAcc.y>=0?'+':''}}${{bAcc.y.toFixed(2)}} | spring: ${{spY>=0?'+':''}}${{spY.toFixed(2)}} | bounce: ${{Math.round(bVal*100)}}%`;
  }} else {{spY*=0.85; svY*=0.85; setMorph('chest_bounce',spY);}}
  ctl.autoRotate=turntableOn; ctl.autoRotateSpeed=1.4;
  if(camGoal){{
    cam.position.lerp(camPosGoal, Math.min(1, dt*8.5));
    ctl.target.lerp(camTgtGoal, Math.min(1, dt*8.5));
    if(cam.position.distanceTo(camPosGoal)<0.006 && ctl.target.distanceTo(camTgtGoal)<0.006) camGoal=null;
  }}
  ctl.update(); renderer.render(scene,cam);
  frames++; const n=performance.now(); if(n-ft>500){{document.getElementById('fps').textContent=Math.round(frames*1000/(n-ft))+'fps'; frames=0; ft=n;}}
}})();
</script></body></html>"""


def _bone_hint_for_asset(pack: str, name: str) -> str:
    nl = name.lower()
    if pack == "equipment01" or any(k in nl for k in ("sword", "dagger", "hammer", "bow", "sceptre", "kalistick", "claw")):
        return "hand_r"
    if pack in ("hats01", "hats02") or any(k in nl for k in ("helmet", "hat", "cap", "casco")):
        return "root"  # `.mhclo` assets are pre-fitted in character space!
    return "root"


def _scan_web_assets(repo_root: Path, cache_dir: Path) -> list[dict[str, Any]]:
    """Collect local CC0 `.mhclo` packs, `.glb` props, and cached/generated `.glb`s."""
    items: list[dict[str, Any]] = []
    packs_dir = repo_root / "assets" / "library" / "packs"
    if packs_dir.is_dir():
        for pack in ("equipment01", "hats02", "hats01", "gloves01", "shirts01", "pants01", "dress01", "suits01", "shoes01"):
            pdir = packs_dir / pack
            if not pdir.is_dir():
                continue
            for mp in sorted(pdir.rglob("*.mhclo")):
                aid = mp.stem
                label = aid.replace("_", " ").replace("-", " ").title()
                for pref in ("Culturalibre ", "Toigo ", "Cortu ", "Grinsegold ", "Joepal ", "O4Saken ", "Namuhekam ", "Elvs ", "Frankyaye ", "Mindfront ", "Learning ", "Jujube ", "Javherre ", "Mrgreaterthan ", "Aethelraed ", "Wdg ", "Scailman ", "Skalldyrssuppe "):
                    if label.startswith(pref):
                        label = label[len(pref):]
                cached_m = (cache_dir / f"{aid}_male.glb").is_file() or (cache_dir / f"{aid}_female.glb").is_file()
                thumb_p = mp.with_suffix(".thumb")
                items.append(
                    {
                        "id": aid,
                        "label": label[:32],
                        "pack": pack,
                        "kind": "mhclo",
                        "path": str(mp.resolve()),
                        "bone_hint": "root",  # pre-fitted & auto-rigged to game_engine skeleton!
                        "cached": cached_m,
                        "thumb_url": f"/assets/thumb/{aid}" if thumb_p.is_file() else "",
                    }
                )
    # Any ready-to-load `.glb` assets directly under `assets/`
    assets_dir = repo_root / "assets"
    if assets_dir.is_dir():
        for gp in sorted(assets_dir.glob("*.glb")):
            items.append(
                {
                    "id": gp.stem,
                    "label": gp.stem.replace("_", " ").title()[:32],
                    "pack": "local_glb",
                    "kind": "glb",
                    "path": str(gp.resolve()),
                    "bone_hint": _bone_hint_for_asset("local_glb", gp.stem),
                    "cached": True,
                }
            )
    # Any generated / cached GLBs inside `cache_dir`
    if cache_dir.is_dir():
        for gp in sorted(cache_dir.glob("gen_*.glb")):
            items.append(
                {
                    "id": gp.stem,
                    "label": gp.stem.replace("gen_", "").replace("_", " ").title()[:32],
                    "pack": "generated",
                    "kind": "glb",
                    "path": str(gp.resolve()),
                    "bone_hint": "root",
                    "cached": True,
                }
            )
    return items


def serve_web_studio(glb_path: str | Path, *, guides_preset: str = "french_bob", open_browser: bool = True) -> None:
    """Serve the 60 FPS Three.js WebGL Studio v5 with live asset browser & Hunyuan3D generator."""
    import base64
    import re as _re
    import subprocess as _sp

    glb_p = Path(glb_path).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    cache_dir = Path("/tmp/studio_asset_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    presets_dir = (repo_root / "data" / "studio_presets").resolve()
    presets_dir.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="cli3d_studio_"))
    shutil.copy2(glb_p, td / "model.glb")
    (td / "index.html").write_text(build_studio_html("model.glb", "[]"), encoding="utf-8")
    save_dir = glb_p.parent
    allowed_roots = ((repo_root / "assets").resolve(), cache_dir.resolve())

    def _is_safe_path(cand: Path) -> bool:
        try:
            rc = cand.resolve()
            return any(rc == r or r in rc.parents for r in allowed_roots)
        except Exception:
            return False

    class _H(SimpleHTTPRequestHandler):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, directory=str(td), **kw)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            if self.path.startswith("/assets/list"):
                self._send_json(200, {"ok": True, "items": _scan_web_assets(repo_root, cache_dir)})
                return
            if self.path.startswith("/assets/thumb/"):
                aid = Path(self.path.split("?", 1)[0]).name
                packs_dir = (repo_root / "assets" / "library" / "packs").resolve()
                hits = list(packs_dir.rglob(f"{aid}.thumb")) if packs_dir.is_dir() else []
                if hits and _is_safe_path(hits[0]):
                    data = hits[0].read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"ok": False, "error": "thumb not found"})
                return
            if self.path.startswith("/cached_assets/"):
                fname = Path(self.path.split("?", 1)[0]).name
                fp = (cache_dir / fname).resolve()
                if fp.parent == cache_dir.resolve() and fp.is_file():
                    data = fp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "model/gltf-binary")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"ok": False, "error": "cached asset not found"})
                return
            if self.path == "/presets/list":
                items = []
                for jp in sorted(presets_dir.glob("*.json")):
                    tp = jp.with_suffix(".png")
                    items.append({
                        "name": jp.stem,
                        "mtime": int(jp.stat().st_mtime),
                        "thumb_url": f"/presets/thumb/{jp.stem}" if tp.is_file() else "",
                    })
                self._send_json(200, {"ok": True, "items": items})
                return
            if self.path.startswith("/presets/thumb/"):
                nm = _re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(self.path.split("?", 1)[0]).name)[:48]
                tp = (presets_dir / f"{nm}.png").resolve()
                if tp.parent == presets_dir and tp.is_file():
                    data = tp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"ok": False, "error": "preset thumb not found"})
                return
            if self.path.startswith("/engine_checks/"):
                fname = Path(self.path.split("?", 1)[0]).name
                fp = (cache_dir / fname).resolve()
                if fp.parent == cache_dir.resolve() and fp.is_file():
                    data = fp.read_bytes()
                    ct = "image/jpeg" if fp.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                    self.send_response(200)
                    self.send_header("Content-Type", ct)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"ok": False, "error": "engine check image not found"})
                return
            super().do_GET()

        def do_POST(self) -> None:
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"invalid json: {exc}"})
                return

            if self.path == "/save-hair":
                try:
                    out_p = save_dir / f"{glb_p.stem}.sculpt.json"
                    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    self._send_json(200, {"ok": True, "path": str(out_p)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/assets/load":
                try:
                    raw_path = Path(str(payload.get("path", "")))
                    if not _is_safe_path(raw_path) or not raw_path.is_file():
                        self._send_json(403, {"ok": False, "error": "asset path not allowed or missing"})
                        return
                    aid = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("id", raw_path.stem)))[:64]
                    gender = "male" if str(payload.get("gender", "female")).lower() == "male" else "female"
                    if raw_path.suffix.lower() == ".glb":
                        dst = cache_dir / raw_path.name
                        if dst.resolve() != raw_path.resolve():
                            shutil.copy2(raw_path, dst)
                        self._send_json(200, {"ok": True, "url": f"/cached_assets/{dst.name}", "bone_hint": payload.get("bone_hint", "root")})
                        return
                    # Convert `.mhclo` on-demand via Blender & cache for instant repeat loads!
                    dst = cache_dir / f"{aid}_{gender}.glb"
                    if not dst.is_file():
                        from gintools.studio_character import export_mhclo_to_glb

                        export_mhclo_to_glb(raw_path, dst, gender=gender)
                    self._send_json(200, {"ok": True, "url": f"/cached_assets/{dst.name}", "bone_hint": "root"})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/presets/save":
                try:
                    nm = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("name", "preset"))).strip("_")[:48] or "preset"
                    preset_obj = payload.get("preset")
                    if not isinstance(preset_obj, dict):
                        self._send_json(400, {"ok": False, "error": "missing preset dict"})
                        return
                    jp = (presets_dir / f"{nm}.json").resolve()
                    tp = (presets_dir / f"{nm}.png").resolve()
                    jp.write_text(json.dumps(preset_obj, indent=2), encoding="utf-8")
                    thumb_ok = False
                    try:
                        from gintools.studio_inspect import render_preset_thumbnail

                        render_preset_thumbnail(glb_p, tp, preset=preset_obj, size=256)
                        thumb_ok = tp.is_file()
                    except Exception:
                        thumb_ok = False
                    self._send_json(200, {"ok": True, "name": nm, "thumb": thumb_ok})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/presets/load":
                try:
                    nm = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("name", ""))).strip("_")[:48]
                    jp = (presets_dir / f"{nm}.json").resolve()
                    if jp.parent != presets_dir or not jp.is_file():
                        self._send_json(404, {"ok": False, "error": "preset not found"})
                        return
                    self._send_json(200, {"ok": True, "name": nm, "preset": json.loads(jp.read_text(encoding="utf-8"))})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/presets/delete":
                try:
                    nm = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("name", ""))).strip("_")[:48]
                    for ext in (".json", ".png"):
                        fp = (presets_dir / f"{nm}{ext}").resolve()
                        if fp.parent == presets_dir and fp.is_file():
                            fp.unlink()
                    self._send_json(200, {"ok": True, "name": nm})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/engine/check":
                try:
                    from gintools.studio_inspect import inspect_character_glb

                    preset_obj = payload.get("preset") if isinstance(payload.get("preset"), dict) else None
                    clip_nm = str(payload.get("clip", "walk"))
                    out_img = cache_dir / f"check_{glb_p.stem}.jpg"
                    rep = inspect_character_glb(glb_p, out_img, preset=preset_obj, clip_name=clip_nm)
                    self._send_json(200, {
                        "ok": True,
                        "image_url": f"/engine_checks/{out_img.name}",
                        "backend": rep["backend"],
                        "elapsed_ms": rep["elapsed_ms"],
                        "visible_meshes": rep["visible_meshes"],
                        "clip": rep["clip"],
                        "audit": rep["audit"],
                    })
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/assets/generate":
                try:
                    img_b64 = str(payload.get("image_b64", ""))
                    if not img_b64:
                        self._send_json(400, {"ok": False, "error": "missing image_b64"})
                        return
                    safe_nm = _re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("name", "custom_prop"))).strip("_")[:48] or "custom_prop"
                    in_ext = Path(str(payload.get("filename", "concept.png"))).suffix.lower()
                    if in_ext not in (".png", ".jpg", ".jpeg", ".webp"):
                        in_ext = ".png"
                    in_img = cache_dir / f"src_{safe_nm}{in_ext}"
                    in_img.write_bytes(base64.b64decode(img_b64))
                    raw_glb = cache_dir / f"raw_{safe_nm}.glb"
                    out_glb = cache_dir / f"gen_{safe_nm}.glb"
                    steps = max(10, min(48, int(payload.get("steps", 20))))
                    want_tex = bool(payload.get("texture", False))
                    fit_mode = str(payload.get("fit_mode", "garment")).lower()
                    region = str(payload.get("region", "full")).lower()
                    gender = "male" if str(payload.get("gender", "female")).lower() == "male" else "female"
                    from gintools.studio_character import _resolve_hunyuan_python, fit_and_rig_glb_to_body

                    cli = repo_root / "scripts" / "hunyuan3d_cli.py"
                    cmd = [_resolve_hunyuan_python(), str(cli), "--image", str(in_img), "--steps", str(steps), "--out", str(raw_glb)]
                    if not want_tex:
                        cmd.append("--no-texture")
                    proc = _sp.run(cmd, capture_output=True, text=True, timeout=600)
                    if proc.returncode != 0 or not raw_glb.is_file():
                        self._send_json(500, {"ok": False, "error": (proc.stderr or proc.stdout)[-400:]})
                        return
                    fit_and_rig_glb_to_body(raw_glb, out_glb, gender=gender, mode=fit_mode, region=region)
                    self._send_json(200, {"ok": True, "url": f"/cached_assets/{out_glb.name}", "label": safe_nm.replace("_", " ").title(), "fit_mode": fit_mode, "region": region})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}/index.html"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"WebGL Studio v5: {url}  (Live Asset Browser + Hunyuan3D · Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(description="Launch Prometheus 3D Studio v5 (WebGL) for a character GLB.")
    _ap.add_argument("glb", help="Path to character .glb file")
    _ap.add_argument("--guides", default="french_bob", help="Initial hair guide preset")
    _ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    _args = _ap.parse_args()
    serve_web_studio(_args.glb, guides_preset=_args.guides, open_browser=not _args.no_browser)
