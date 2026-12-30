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
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D Studio v4</title>
<style>
:root{{--bg:rgba(13,18,25,.94);--card:#18202c;--line:#2a3748;--accent:#66e0a3;--txt:#e9f0f7;--muted:#8fa3b8}}
body{{margin:0;background:#121820;color:var(--txt);font-family:system-ui,-apple-system,sans-serif;overflow:hidden;user-select:none}}
#topbar{{position:fixed;top:10px;left:328px;display:flex;gap:6px;align-items:center;background:var(--bg);backdrop-filter:blur(10px);padding:6px 10px;border-radius:10px;border:1px solid var(--line);font-size:11px;z-index:20}}
#topbar button{{padding:5px 10px;border-radius:7px;font-weight:600}}
#topbar .tool-on{{background:#24473d;border-color:#5bd198;color:#ecfff5}}
#topbar .tool-hair{{background:#3b2c59;border-color:#a78bfa;color:#f6f0ff}}
#topbar .tool-body{{background:#194436;border-color:#34d399;color:#eafff6}}
#topbar .tool-tear{{background:#4d1e2f;border-color:#f472b6;color:#ffe6f2}}
#topbar .tool-fluid{{background:#133e52;border-color:#38bdf8;color:#e0f7ff}}
#hud{{position:fixed;top:10px;left:10px;background:var(--bg);backdrop-filter:blur(12px);padding:12px 13px;border-radius:12px;border:1px solid var(--line);width:306px;font-size:11.5px;max-height:94vh;overflow:auto;z-index:20}}
#hud h3{{margin:0 0 8px;font-size:13px;color:var(--accent);display:flex;justify-content:space-between;align-items:center;letter-spacing:.2px}}
.tabs{{display:flex;gap:3px;margin-bottom:9px;background:#0e141b;padding:3px;border-radius:8px;border:1px solid #202b38}}
.tabs button{{flex:1;padding:5px 2px;font-size:10.5px;cursor:pointer;background:transparent;border:none;color:var(--muted);border-radius:6px;font-weight:600}}
.tabs button.active{{background:#22423a;color:#eafff4}}
.card{{background:var(--card);border:1px solid #243141;border-radius:8px;padding:8px 9px;margin:7px 0}}
.card-t{{font-weight:700;font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#9eb6cf;margin-bottom:5px}}
.srow{{margin:5px 0}}
.srow-top{{display:flex;justify-content:space-between;font-size:10.5px;color:#d2dfec;margin-bottom:1px}}
.srow-val{{color:#7ef0be;font-variant-numeric:tabular-nums;font-weight:600}}
label{{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:6px;font-size:10.5px}}
input[type=range]{{width:100%;accent-color:var(--accent);margin:0;cursor:pointer}}
label input[type=range]{{width:128px}}
input[type=color]{{width:42px;height:21px;padding:0;border:1px solid #3a4a5e;border-radius:4px;background:none;cursor:pointer}}
select,button{{background:#212c39;color:var(--txt);border:1px solid #36475a;border-radius:6px;padding:4px 7px;cursor:pointer;font-size:10.5px;transition:.12s}}
button:hover{{border-color:#647c96}}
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
<div id="topbar">
  <span style="color:var(--muted);font-weight:600">TOOL:</span>
  <button id="tb-orbit" class="tool-on">Orbit</button>
  <button id="tb-hair">Hair Sculpt</button>
  <button id="tb-body">Body Sculpt</button>
  <button id="tb-tear">Garment Tear</button>
  <button id="tb-fluid">Fluids</button>
  <span id="tb-hint" style="color:var(--muted);margin-left:4px">Drag to orbit</span>
</div>
<div id="hud">
  <h3><span>Prometheus 3D Studio v4</span><span id="fps" style="font-size:10px;color:var(--muted)">60fps</span></h3>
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
      <div class="card-t">Physics (3D Spring Jiggle)</div>
      <div class="srow"><div class="srow-top"><span>Bounce Intensity</span><span class="srow-val" id="v-phys">75%</span></div><input id="s-phys" type="range" min="0" max="1" step="0.05" value="0.75"></div>
      <div class="row">
        <button id="btn-test-bounce" style="background:#1e3a5f;border-color:#60a5fa">Test Bounce</button>
        <button id="btn-test-shake" style="background:#3b2c59;border-color:#a78bfa">Shake</button>
      </div>
      <div id="phys-bar">acc_y: +0.00 | spring: +0.00 | bounce: +0%</div>
    </div>
  </div>
  <div id="tab-face" style="display:none">
    <div class="card"><div class="card-t">Face Presets</div><div class="row" id="face-presets"></div></div>
    <div class="card"><div class="card-t">Facial Features</div><div id="face-sliders"></div></div>
  </div>
  <div id="tab-hair" style="display:none">
    <div class="card">
      <div class="card-t">Color &amp; Ombre (Live!)</div>
      <label><span>Root Color</span><input id="hc-root" type="color" value="#3d2418"></label>
      <label><span>Tip Color</span><input id="hc-tip" type="color" value="#8c4e28"></label>
      <label><span>Tint Strength</span><input id="hc-mix" type="range" min="0" max="1" step="0.05" value="0.0"></label>
      <label><span>Brightness</span><input id="hc-bright" type="range" min="0.4" max="2.4" step="0.05" value="1.0"></label>
      <div class="row" id="hc-swatches"></div>
    </div>
    <div class="card">
      <div class="card-t">Live Hair Modifiers</div>
      <label><span>Volume</span><input id="hm-vol" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Length</span><input id="hm-len" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Width</span><input id="hm-wid" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Droop / Gravity</span><input id="hm-drp" type="range" min="-0.5" max="1.0" step="0.04" value="0"></label>
      <label><span>Opacity</span><input id="hm-op" type="range" min="0.2" max="1.0" step="0.04" value="1.0"></label>
    </div>
  </div>
  <div id="tab-sculpt" style="display:none">
    <div class="card">
      <div class="card-t">Hair Brushes (Shift+Drag)</div>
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
      <div class="card-t">Body Sculpt Brushes (Shift+Drag)</div>
      <div class="row" id="body-brushes">
        <button data-bb="inflate" class="active-b">Inflate</button>
        <button data-bb="deflate">Deflate</button>
        <button data-bb="grab">Grab</button>
        <button data-bb="smooth">Smooth</button>
        <button data-bb="pinch">Pinch</button>
      </div>
      <label><span>Symmetry X</span><input id="bb-sym" type="checkbox" checked></label>
      <label><span>Auto-Fit Clothes</span><input id="bb-fit" type="checkbox" checked></label>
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
      <div class="card-t" style="display:flex;align-items:center">Outfits <span id="out-badge">Bodysuit</span></div>
      <div class="row" id="out-presets">
        <button id="out-naked">Naked</button>
        <button id="out-bodysuit" class="out-on">Bodysuit</button>
        <button id="out-dress">Dress</button>
        <button id="out-glam">Glam</button>
        <button id="out-all">All</button>
      </div>
    </div>
    <div class="card">
      <div class="card-t">Garment / Bodysuit Material</div>
      <label><span>Target</span><select id="fab-target"></select></label>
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
        </select>
      </label>
      <label><span>Pattern</span>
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
      <label><span>Pattern Scale X</span><input id="pat-sx" type="range" min="2" max="28" step="1" value="10"></label>
      <label><span>Pattern Scale Y</span><input id="pat-sy" type="range" min="2" max="28" step="1" value="10"></label>
      <label><span>Offset X</span><input id="pat-ox" type="range" min="0" max="1" step="0.02" value="0"></label>
      <label><span>Offset Y</span><input id="pat-oy" type="range" min="0" max="1" step="0.02" value="0"></label>
      <label><span>Rotation</span><input id="pat-rot" type="range" min="0" max="180" step="5" value="0"></label>
      <label><span>Line Thickness</span><input id="pat-lw" type="range" min="0.15" max="1.6" step="0.05" value="0.55"></label>
      <label><span>Openness</span><input id="pat-open" type="range" min="0.15" max="0.88" step="0.02" value="0.52"></label>
      <label><span>Alpha Cutoff</span><input id="pat-cut" type="range" min="0.10" max="0.90" step="0.05" value="0.45"></label>
      <label><span>Invert Pattern</span><input id="pat-inv" type="checkbox"></label>
      <label><span>Roughness</span><input id="fab-rough" type="range" min="0.04" max="1.0" step="0.02" value="0.45"></label>
      <label><span>Metallic</span><input id="fab-metal" type="range" min="0" max="1.0" step="0.02" value="0.08"></label>
    </div>
    <div class="card">
      <div class="card-t">Tear / Damage Brush (Drag or Shift+Drag)</div>
      <div class="row" id="tear-styles">
        <button data-ts="rip" class="active-b">Rip</button>
        <button data-ts="slash">Slash</button>
        <button data-ts="hole">Hole</button>
        <button data-ts="ladder">Run</button>
        <button data-ts="repair">Repair</button>
      </div>
      <label><span>Tear Size</span><input id="ts-size" type="range" min="4" max="42" step="1" value="16"></label>
      <div style="display:flex;align-items:center;gap:8px;margin:5px 0">
        <canvas id="tear-prev" width="84" height="84" style="border:1px solid #36475a;border-radius:6px;background:#fff"></canvas>
        <div style="display:flex;flex-direction:column;gap:4px;flex:1">
          <button id="btn-test-rip" style="background:#4d1e2f;border-color:#f472b6">Test Rip on Target</button>
          <button id="btn-clear-tear">Clear Tears</button>
          <button id="btn-save-tear" style="background:#1f4b38;border-color:#5bd198">Save Tear Map</button>
        </div>
      </div>
    </div>
    <div class="card">
      <div class="card-t">Fluid / Soak Brushes (Drag or Shift+Drag)</div>
      <div class="row" id="fluid-styles">
        <button data-fl="water" class="active-b">Soak</button>
        <button data-fl="sweat">Sweat</button>
        <button data-fl="slime">Slime</button>
        <button data-fl="dry">Dry</button>
      </div>
      <label><span>Fluid Size</span><input id="fl-size" type="range" min="6" max="42" step="1" value="18"></label>
      <label><span>Wetness</span><input id="fl-amt" type="range" min="0.15" max="1.0" step="0.05" value="0.72"></label>
      <div class="row">
        <button id="btn-soak-all" style="background:#133e52;border-color:#38bdf8">Soak Target</button>
        <button id="btn-dry-all">Dry All</button>
      </div>
    </div>
    <div class="card">
      <div class="card-t">Per-Part FX / Water / Gel Mode</div>
      <label><span>FX Target</span><select id="fx-target"><option value="__all__">Whole Character</option></select></label>
      <div class="row" id="fx-modes">
        <button data-fx="normal" class="out-on">Normal</button>
        <button data-fx="water">Water</button>
        <button data-fx="gel">Gel / Slime</button>
        <button data-fx="wet">Wet Gloss</button>
        <button data-fx="chrome">Chrome</button>
        <button data-fx="holo">Hologram</button>
      </div>
      <label><span>FX / Slime Color</span><input id="fx-col" type="color" value="#22d3ee"></label>
      <label><span>FX Opacity</span><input id="fx-op" type="range" min="0.20" max="1.0" step="0.02" value="0.70"></label>
      <label><span>FX Roughness</span><input id="fx-rough" type="range" min="0.02" max="1.0" step="0.02" value="0.05"></label>
      <label><span>FX Clearcoat</span><input id="fx-coat" type="range" min="0.0" max="1.0" step="0.05" value="1.0"></label>
      <label><span>FX Metalness</span><input id="fx-metal" type="range" min="0.0" max="1.0" step="0.02" value="0.06"></label>
      <label><span>FX Glow</span><input id="fx-glow" type="range" min="0.0" max="1.0" step="0.05" value="0.16"></label>
      <label><span>Wobble Amp</span><input id="fx-wob" type="range" min="0.0" max="0.08" step="0.004" value="0.024"></label>
      <label><span>Wobble Speed</span><input id="fx-wspd" type="range" min="0.5" max="8.0" step="0.2" value="3.2"></label>
    </div>
    <div class="card"><div class="card-t">Visible Layers</div><div id="layer-list"></div></div>
  </div>
  <div id="status">Loading {model_filename}…</div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';

const scene = new THREE.Scene(); scene.background = new THREE.Color(0x121820);
const cam = new THREE.PerspectiveCamera(36, innerWidth/innerHeight, 0.04, 100);
const renderer = new THREE.WebGLRenderer({{antialias:true}}); renderer.setSize(innerWidth, innerHeight); renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xe4eeff, 0x262930, 1.38));
const key = new THREE.DirectionalLight(0xfff4e6, 2.15); key.position.set(2,4,3); scene.add(key);
const rim = new THREE.DirectionalLight(0x88b4ff, 1.15); rim.position.set(-2,2,-3); scene.add(rim);
scene.add(new THREE.GridHelper(4, 16, 0x334155, 0x222c38));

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
    orbit:'Drag to orbit',
    hair:'Drag on hair to sculpt/freeze (Right-Drag orbits)',
    body:'Drag on body to sculpt (X symmetry)',
    tear:'Drag on any visible garment to rip/repair',
    fluid:'Drag on body or clothes to soak/slime/dry',
  }}[t];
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
const FACE_PRESETS={{default:{{}},sharp:{{face_width:-.3,jaw_width:-.45,chin_length:.35,cheekbones:.7,nose_size:-.15,nose_width:-.35,brow_height:-.2,eye_size:.15}},soft:{{face_width:.3,jaw_width:-.3,chin_length:-.35,cheekbones:.35,nose_size:-.3,brow_height:.25,eye_size:.65,lip_fullness:.6}},heroic:{{face_width:.25,jaw_width:.75,chin_length:.35,cheekbones:.55,nose_size:.25,brow_height:-.45}},elf:{{face_width:-.3,jaw_width:-.52,chin_length:.4,cheekbones:.75,nose_size:-.2,nose_width:-.4,brow_height:.35,eye_size:.8,eye_spacing:.35}},rugged:{{face_width:.5,jaw_width:.95,chin_length:.4,cheekbones:.45,nose_size:.55,nose_width:.5,brow_height:-.65,eye_size:-.25}}}};
const HAIR_SWATCHES=[['#16161a','#2c2f3a'],['#3d2418','#6b3f28'],['#7c2d12','#d97706'],['#d4b46a','#f7e5b0'],['#9ca3af','#e5e7eb'],['#06b6d4','#a855f7'],['#be185d','#fda4af']];
const SUIT_SWATCHES=[['#111318',0.12,0.22],['#cc1f2c',0.22,0.12],['#06b6d4',0.18,0.40],['#f1f5f9',0.26,0.08],['#059669',0.24,0.28],['#eab308',0.22,0.75]];
// Match BOTH glTF node names ('Body','Bodysuit','Hair') AND raw mesh names ('base','heroine_suit_1','o4saken_long01')!
const isBodyName=(name)=>/^(body|base)$/i.test(name);
const isHairName=(name)=>/(^hair|long01|braid|bob|beard)/i.test(name);
const isGarment=(name)=>!(isBodyName(name)||isHairName(name)||/(eye|brow|lash)/i.test(name));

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

// === Per-Garment Material, Color & Granular 8-Pattern Net/Lace Generator ===
function syncTearPreview(en){{
  const pv=document.getElementById('tear-prev'); if(!pv) return;
  const pctx=pv.getContext('2d'); pctx.fillStyle='#ffffff'; pctx.fillRect(0,0,84,84);
  if(en && en.tearCanvas) pctx.drawImage(en.tearCanvas,0,0,84,84);
}}
function drawCutoutPattern(ctx, pat, sx, sy, ox, oy, rotDeg, lwMul, openness, invert){{
  const W=256, H=256;
  const fg=invert?'#000000':'#ffffff', bg=invert?'#ffffff':'#000000';
  ctx.save();
  ctx.fillStyle=fg; ctx.fillRect(0,0,W,H);
  ctx.translate(W/2,H/2); ctx.rotate(rotDeg*Math.PI/180); ctx.translate(-W/2+ox*W,-H/2+oy*H);
  const stX=Math.max(9, Math.round(W/Math.max(2,sx)));
  const stY=Math.max(9, Math.round(H/Math.max(2,sy)));
  const st=0.5*(stX+stY);
  const lw=Math.max(1.2, st*(1-openness)*lwMul);
  ctx.fillStyle=bg; ctx.strokeStyle=bg; ctx.lineCap='round'; ctx.lineJoin='round';
  const span=W*1.6;
  if(pat==='fishnet'){{
    const rx=stX*0.44*openness/0.52, ry=stY*0.44*openness/0.52;
    for(let y=-span;y<=span;y+=stY) for(let x=-span;x<=span;x+=stX){{
      const sh=((Math.round(y/stY)%2)?stX/2:0);
      ctx.beginPath(); ctx.moveTo(x+sh,y-ry*0.72); ctx.lineTo(x+sh+rx*0.72,y); ctx.lineTo(x+sh,y+ry*0.72); ctx.lineTo(x+sh-rx*0.72,y); ctx.closePath(); ctx.fill();
    }}
  }} else if(pat==='hexnet'){{
    const rx=stX*0.42*openness/0.52, ry=stY*0.42*openness/0.52, dy=stY*0.866;
    for(let row=-12;row<=Math.ceil(span/dy)+6;row++) for(let col=-12;col<=Math.ceil(span/stX)+6;col++){{
      const cx=col*stX+((row%2)?stX/2:0), cy=row*dy;
      ctx.beginPath();
      for(let k=0;k<6;k++){{const a=k*Math.PI/3+Math.PI/6; const px=cx+Math.cos(a)*rx, py=cy+Math.sin(a)*ry; if(k===0)ctx.moveTo(px,py); else ctx.lineTo(px,py);}}
      ctx.closePath(); ctx.fill();
    }}
  }} else if(pat==='lace_floral'){{
    const r=st*0.30*openness/0.52;
    for(let y=-span;y<span;y+=stY) for(let x=-span;x<span;x+=stX){{
      for(let k=0;k<6;k++){{const a=k*Math.PI/3; ctx.beginPath(); ctx.arc(x+Math.cos(a)*stX*0.26, y+Math.sin(a)*stY*0.26, r*0.45, 0, Math.PI*2); ctx.fill();}}
      ctx.beginPath(); ctx.arc(x,y,r*0.28,0,Math.PI*2); ctx.fill();
    }}
  }} else if(pat==='lace_eyelet'){{
    const rx=stX*0.34*openness/0.52, ry=stY*0.34*openness/0.52;
    for(let y=-span;y<span;y+=stY) for(let x=-span;x<span;x+=stX){{
      const sh=((Math.round(y/stY)%2)?stX/2:0);
      ctx.beginPath(); ctx.ellipse(x+sh,y,rx,ry,0,0,Math.PI*2); ctx.fill();
    }}
  }} else if(pat==='grid'){{
    const px=Math.max(1.2,lw*(stX/st)*0.7), py=Math.max(1.2,lw*(stY/st)*0.7);
    for(let y=-span;y<span;y+=stY) for(let x=-span;x<span;x+=stX) ctx.fillRect(x+px, y+py, Math.max(2,stX-px*2), Math.max(2,stY-py*2));
  }} else if(pat==='stripes'){{
    const sw=Math.max(1.8, stX*openness);
    for(let x=-span;x<span;x+=stX) ctx.fillRect(x+(stX-sw)/2, -span, sw, span*2);
  }} else if(pat==='hearts'){{
    const hs=st*0.34*openness/0.52;
    for(let y=-span;y<span;y+=stY) for(let x=-span;x<span;x+=stX){{
      const sh=((Math.round(y/stY)%2)?stX/2:0);
      ctx.beginPath(); ctx.moveTo(x+sh,y+hs*0.85);
      ctx.bezierCurveTo(x+sh-hs*1.4,y-hs*0.15, x+sh-hs*0.8,y-hs*1.2, x+sh,y-hs*0.35);
      ctx.bezierCurveTo(x+sh+hs*0.8,y-hs*1.2, x+sh+hs*1.4,y-hs*0.15, x+sh,y+hs*0.85); ctx.fill();
    }}
  }} else if(pat==='chevron'){{
    ctx.lineWidth=Math.max(1.8, lw*0.8);
    for(let y=-span;y<span;y+=stY){{
      ctx.beginPath();
      for(let x=-span;x<=span;x+=stX){{ctx.lineTo(x,y); ctx.lineTo(x+stX/2,y+stY*0.48);}}
      ctx.stroke();
    }}
  }}
  ctx.restore();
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
  const m=en.mat;
  m.roughness=rough; m.metalness=metal;
  if(mix>0.01) {{ m.color.lerpColors(new THREE.Color(0xffffff), col, mix); if(mix>0.65 && en.origMap) m.map=null; }}
  else {{ m.color.set(0xffffff); if(en.origMap) m.map=en.origMap; }}
  if(pat!=='none'){{
    ensureTearCanvas(en);
    drawCutoutPattern(en.tearCanvas.getContext('2d'), pat, sx, sy, ox, oy, rot, lw, pOpen, pInv);
    en.tearTex.needsUpdate=true; m.alphaMap=en.tearTex; m.alphaTest=pCut; m.transparent=false; m.depthWrite=true; m.side=THREE.DoubleSide;
    syncTearPreview(en);
  }} else if(!en.hasPaintedTear) {{
    m.alphaMap=en.origAlphaMap; m.alphaTest=en.origAlphaTest; m.transparent=false; m.depthWrite=true;
    syncTearPreview(null);
  }}
  m.needsUpdate=true;
}}
document.getElementById('fab-sel').onchange=(e)=>{{
  const p={{original:[.45,.08],latex:[.10,.25],silk:[.20,.14],vinyl:[.12,.38],leather:[.40,.08],linen:[.92,.0]}}[e.target.value];
  if(p){{document.getElementById('fab-rough').value=p[0]; document.getElementById('fab-metal').value=p[1];}}
  applyGarmentStyle();
}};
['fab-col','fab-tint','fab-rough','fab-metal','pat-sel','pat-sx','pat-sy','pat-ox','pat-oy','pat-rot','pat-lw','pat-open','pat-cut','pat-inv'].forEach(id=>{{
  const el=document.getElementById(id); if(el) el.addEventListener(el.type==='checkbox'||el.tagName==='SELECT'?'change':'input', applyGarmentStyle);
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
  const needCompile=(en.mat.alphaMap!==en.tearTex);
  en.mat.alphaMap=en.tearTex; en.mat.alphaTest=+document.getElementById('pat-cut').value; en.mat.transparent=false; en.mat.depthWrite=true; en.mat.side=THREE.DoubleSide;
  if(needCompile) en.mat.needsUpdate=true;
  syncTearPreview(en);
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

// === Fluid / Soak Brushes & Whole-Character Water / Gel / Chrome / Hologram FX ===
let fluidStyle='water', fxMode='normal';
const wetMap=new Map(); // mesh.name -> {{mesh, origMat, origRough, origCol, wetCanvas, wetTex, roughCanvas, roughTex, hasWet}}
document.querySelectorAll('#fluid-styles button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#fluid-styles button').forEach(x=>x.classList.remove('active-b'));
  b.classList.add('active-b'); fluidStyle=b.dataset.fl; setTool('fluid');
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
  w={{mesh, origMat:mesh.material, origRough:mesh.material.roughness, origMap:mesh.material.map, wetCanvas:wc, wetTex:wt, roughCanvas:rc2, roughTex:rt, hasWet:false, baseR}};
  wetMap.set(mesh.name, w);
  return w;
}}
function applyWetVisuals(w){{
  if(fxMode!=='normal') return;
  const m=w.mesh.material;
  m.roughnessMap=w.roughTex; m.roughness=1.0;
  // Blend subtle wet darkening directly into albedo if solid color or preserve map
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
    if(clothMap.has(mesh.name)){{
      const en=clothMap.get(mesh.name);
      if(en.origMap && en.mat.map && en.mat.map!==en.origMap) en.mat.map=en.origMap;
    }}
    mesh.material.color.lerp(new THREE.Color(0xffffff), 0.15);
  }} else if(fluidStyle==='sweat'){{
    for(let k=0;k<8;k++){{
      const dx=(Math.random()-0.5)*sz*1.6, dy=(Math.random()-0.5)*sz*1.6, rr=1.5+Math.random()*3.0;
      const g=Math.round((1-amt*0.9)*40);
      rctx.fillStyle=`rgb(${{g}},${{g}},${{g}})`; rctx.beginPath(); rctx.arc(cx+dx,cy+dy,rr,0,Math.PI*2); rctx.fill();
    }}
  }} else if(fluidStyle==='slime'){{
    const col=document.getElementById('fx-col').value;
    rctx.fillStyle='rgb(12,12,12)'; rctx.beginPath(); rctx.arc(cx,cy,sz,0,Math.PI*2); rctx.fill();
    wctx.fillStyle=col; wctx.globalAlpha=amt*0.7; wctx.beginPath(); wctx.arc(cx,cy,sz,0,Math.PI*2); wctx.fill(); wctx.globalAlpha=1.0;
    mesh.material.color.lerp(new THREE.Color(col), 0.10*amt);
  }} else {{
    // water soak: darkens cloth + drops roughness to glistening wet 0.06!
    const g=Math.round(Math.max(14, 255*(1-amt*0.92)));
    rctx.fillStyle=`rgba(${{g}},${{g}},${{g}},${{amt*0.65}})`;
    rctx.beginPath(); rctx.arc(cx,cy,sz,0,Math.PI*2); rctx.fill();
    if(isGarment(mesh.name)) mesh.material.color.multiplyScalar(1 - amt*0.08);
  }}
  applyWetVisuals(w);
}}
document.getElementById('btn-soak-all').onclick=()=>{{
  const tgt=document.getElementById('fx-target').value;
  const targets=(tgt==='__all__')?layerMeshes.filter(m=>m.visible):layerMeshes.filter(m=>m.name===tgt);
  targets.forEach(m=>{{
    const w=ensureWetEntry(m); w.hasWet=true;
    const rctx=w.roughCanvas.getContext('2d'); rctx.fillStyle='rgb(16,16,16)'; rctx.fillRect(0,0,256,256);
    if(isGarment(m.name)) m.material.color.multiplyScalar(0.68);
    m.material.roughness=1.0; m.material.roughnessMap=w.roughTex; m.material.metalness=Math.max(m.material.metalness||0,0.12);
    w.roughTex.needsUpdate=true; m.material.needsUpdate=true;
  }});
  setStatus('Soaked '+(tgt==='__all__'?'visible outfit & skin!':tgt+'!'));
}};
document.getElementById('btn-dry-all').onclick=()=>{{
  layerMeshes.forEach(m=>{{
    const w=wetMap.get(m.name);
    if(w){{w.hasWet=false; m.material.roughnessMap=null; m.material.roughness=w.origRough; m.material.color.set(0xffffff); m.material.needsUpdate=true;}}
  }});
  applyGarmentStyle();
  setStatus('Dried all surfaces.');
}};

const meshFxMap=new Map(); // per-mesh FX mode ('normal'|'water'|'gel'|'wet'|'chrome'|'holo')
function applyCharacterFX(mode){{
  fxMode=mode;
  const tgt=document.getElementById('fx-target').value;
  const targets=(tgt==='__all__')?layerMeshes:layerMeshes.filter(m=>m.name===tgt);
  document.querySelectorAll('#fx-modes button').forEach(b=>b.classList.toggle('out-on', b.dataset.fx===mode));
  const fxCol=new THREE.Color(document.getElementById('fx-col').value);
  const op=+document.getElementById('fx-op').value, rg=+document.getElementById('fx-rough').value;
  const cc=+document.getElementById('fx-coat').value, mt=+document.getElementById('fx-metal').value;
  const gl=+document.getElementById('fx-glow').value;
  targets.forEach(m=>{{
    if(!m.userData.origMat) m.userData.origMat=m.material;
    meshFxMap.set(m.name, mode);
    if(mode==='normal'){{
      m.material=m.userData.origMat;
      m.material.needsUpdate=true;
    }} else if(mode==='water'){{
      m.material=new THREE.MeshPhysicalMaterial({{color:fxCol.clone().lerp(new THREE.Color(0xcffafe),0.5),roughness:rg,metalness:mt,transparent:op<0.99,opacity:op,reflectivity:1.0,clearcoat:cc,clearcoatRoughness:0.02,depthWrite:true,side:THREE.DoubleSide}});
    }} else if(mode==='gel'){{
      m.material=new THREE.MeshPhysicalMaterial({{color:fxCol,roughness:rg,metalness:mt,transparent:op<0.99,opacity:op,emissive:fxCol.clone().multiplyScalar(gl),clearcoat:cc,clearcoatRoughness:0.04,depthWrite:true,side:THREE.DoubleSide}});
    }} else if(mode==='wet'){{
      const wm=m.userData.origMat.clone();
      wm.roughness=Math.min(0.18,rg+0.03); wm.metalness=Math.max(wm.metalness||0,mt);
      if(isGarment(m.name)) wm.color.multiplyScalar(0.72);
      m.material=wm;
    }} else if(mode==='chrome'){{
      m.material=new THREE.MeshStandardMaterial({{color:fxCol.clone().lerp(new THREE.Color(0xffffff),0.65),metalness:Math.max(0.85,mt),roughness:Math.max(0.03,rg),side:THREE.DoubleSide}});
    }} else if(mode==='holo'){{
      m.material=new THREE.MeshBasicMaterial({{color:fxCol,wireframe:true,transparent:true,opacity:Math.max(0.25,op),side:THREE.DoubleSide}});
    }}
  }});
  const anyAnim=Array.from(meshFxMap.values()).some(v=>v==='gel'||v==='water');
  if(!anyAnim && rootObj){{const s=1+0.1*heightVal; rootObj.scale.set(s,s,s);}}
  setStatus('FX '+mode+' -> '+(tgt==='__all__'?'Whole Character':tgt));
}}
document.querySelectorAll('#fx-modes button').forEach(b=>b.onclick=()=>applyCharacterFX(b.dataset.fx));
['fx-col','fx-op','fx-rough','fx-coat','fx-metal','fx-glow'].forEach(id=>{{
  const el=document.getElementById(id); if(el) el.addEventListener('input',()=>{{if(fxMode!=='normal') applyCharacterFX(fxMode);}});
}});

// Brush State & Unified Shift+Drag Handler (Hair, Body w/ X Symmetry + Clothes Follow, Garment Tear!)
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
    const visAll=layerMeshes.filter(m=>m.visible && !isHairName(m.name));
    const hits=rc.intersectObjects(visAll,false);
    if(hits.length && hits[0].uv){{brushing=true; ctl.enabled=false; paintFluidUV(hits[0].object, hits[0].uv); setStatus(`Fluid (${{fluidStyle}}) on ${{hits[0].object.name}}`);}}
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
    const visAll=layerMeshes.filter(m=>m.visible && !isHairName(m.name));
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
    targets.forEach(mesh=>{{
      const pa=mesh.geometry.attributes.position, na=mesh.geometry.attributes.normal;
      const arr=pa.array, narr=na?na.array:null, invM=mesh.matrixWorld.clone().invert();
      let moved=false;
      for(let i=0;i<arr.length;i+=3){{
        tmpW.set(arr[i],arr[i+1],arr[i+2]).applyMatrix4(mesh.matrixWorld);
        let vMoved=false;
        for(let hi=0;hi<hitsPts.length;hi++){{
          const hp=hitsPts[hi], dv=dVecs[hi], d=tmpW.distanceTo(hp);
          if(d<rad){{
            const f=Math.pow(1-d/rad,2)*str*0.014;
            if(bodyBrush==='grab') tmpW.addScaledVector(dv, Math.pow(1-d/rad,2)*str*1.2);
            else if(bodyBrush==='pinch') tmpW.lerp(hp, f*8.0);
            else if(bodyBrush==='smooth') tmpW.lerp(new THREE.Vector3(tmpW.x*0.996,tmpW.y,tmpW.z*0.996), f*8.0);
            else if(narr){{
              tmpN.set(narr[i],narr[i+1],narr[i+2]).transformDirection(mesh.matrixWorld);
              tmpW.addScaledVector(tmpN, bodyBrush==='deflate'?-f:f);
            }}
            vMoved=true;
          }}
        }}
        if(vMoved){{tmpW.applyMatrix4(invM); arr[i]=tmpW.x; arr[i+1]=tmpW.y; arr[i+2]=tmpW.z; moved=true;}}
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
  const morphNames=new Set(), layerList=document.getElementById('layer-list'), fabSel=document.getElementById('fab-target'), fxSel=document.getElementById('fx-target'), cbs=[], layerRows=[], layerTags=[];
  root.traverse(o=>{{
    if(o.isBone && /spine_03|spine02|pelvis/i.test(o.name) && (!chestBone||/spine_03/i.test(o.name))) chestBone=o;
    if(o.isMesh){{
      layerMeshes.push(o);
      if(fxSel){{const fo=document.createElement('option'); fo.value=o.name; fo.textContent=o.name; fxSel.appendChild(fo);}}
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
        bodyObj={{mesh:o,origPos:new Float32Array(o.geometry.attributes.position.array)}};
      }}
      if(isGarment(o.name) && o.material){{
        o.geometry=o.geometry.clone();
        clothMap.set(o.name,{{mesh:o,mat:o.material,origMap:o.material.map,origRough:o.material.roughness,origMetal:o.material.metalness,origAlphaMap:o.material.alphaMap,origAlphaTest:o.material.alphaTest,fabric:'original',hasPaintedTear:false,tearCanvas:null,tearTex:null}});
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
  // Mutually exclusive Outfit Presets matching BOTH glTF node names ('Bodysuit','Dress','HeroBoots','AnkleBoots') AND mesh names!
  const OUTFIT_RULES={{
    naked:{{btn:'out-naked',label:'Naked Base',primary:'',fn:n=>!isGarment(n)}},
    bodysuit:{{btn:'out-bodysuit',label:'Bodysuit',primary:'Bodysuit',fn:n=>!isGarment(n)||/^(bodysuit|heroine_suit_1|heroboots|heroine_boots_1|gloves|hero-heroine_gloves_2)$/i.test(n)}},
    dress:{{btn:'out-dress',label:'Dress',primary:'Dress',fn:n=>!isGarment(n)||/^(dress|dress_bodice_ruffle_skirt|highsocks|ankleboots|boots_ankle)$/i.test(n)}},
    glam:{{btn:'out-glam',label:'Glam',primary:'HalterTop',fn:n=>!isGarment(n)||/^(haltertop|turtleneck_halter|miniskirt|mini_skirt_01|highsocks|ankleboots|boots_ankle|gloves|hero-heroine_gloves_2)$/i.test(n)}},
    all:{{btn:'out-all',label:'All Layers',primary:'',fn:()=>true}},
  }};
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
  }}
  selectGarmentFn=(name, ensureVis)=>{{
    if(!clothMap.has(name)) return;
    fabSel.value=name;
    if(ensureVis){{
      layerMeshes.forEach((m,i)=>{{if(m.name===name && !m.visible){{m.visible=true; cbs[i].checked=true;}}}});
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
  if(layerMeshes.some(m=>/^(bodysuit|heroine_suit_1)$/i.test(m.name))) applyOutfitKey('bodysuit');
  else syncOutfitUI();

  const bBox=document.getElementById('body-sliders');
  if(morphNames.has('chest_flat') && morphNames.has('chest_full'))
    makeCleanSlider(bBox,'bust','Bust Size',0,-1,1,0.04,cupFmt,v=>{{chestVal=v; setMorph('chest_flat',Math.max(0,-v)); setMorph('chest_full',Math.max(0,v));}});
  if(morphNames.has('chest_soft') && morphNames.has('chest_firm'))
    makeCleanSlider(bBox,'bust_shape','Bust Shape (Soft↔Firm)',0,-1,1,0.04,pct,v=>{{firmVal=0.5+0.5*v; setMorph('chest_soft',Math.max(0,-v)); setMorph('chest_firm',Math.max(0,v));}});
  if(morphNames.has('build_lean') && morphNames.has('build_full'))
    makeCleanSlider(bBox,'build','Build (Lean↔Full)',0,-1,1,0.04,pct,v=>{{setMorph('build_lean',Math.max(0,-v)); setMorph('build_full',Math.max(0,v));}});
  if(morphNames.has('waist_slim') && morphNames.has('waist_full'))
    makeCleanSlider(bBox,'waist','Waist (Slim↔Wide)',0,-1,1,0.04,pct,v=>{{setMorph('waist_slim',Math.max(0,-v)); setMorph('waist_full',Math.max(0,v));}});
  if(morphNames.has('glam_hourglass'))
    makeCleanSlider(bBox,'glam_hourglass','Hourglass Curve',0,0,1,0.04,pct,v=>setMorph('glam_hourglass',v));
  for(const [k,lbl,lo] of [['muscle','Muscle',0],['shoulders','Shoulders',-1],['hips','Hips',-1],['glutes','Glutes',-1],['thighs','Thighs',-1],['arms','Arms',-1],['custom_fit','Custom Ref Fit',0]])
    if(morphNames.has(k)) makeCleanSlider(bBox,k,lbl,0,lo,1,0.04,pct,v=>setMorph(k,v));
  makeCleanSlider(bBox,'height','Height',0,-1,1,0.05,cmFmt,v=>{{heightVal=v; const s=1+0.1*v; root.scale.set(s,s,s);}});
  const bpRow=document.getElementById('body-presets');
  Object.entries(BODY_PRESETS).forEach(([pn,pv])=>{{const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{Object.entries(bodySliderMap).forEach(([k,inp])=>{{if(!['height','bust','bust_shape','build','waist','glam_hourglass','muscle','shoulders','hips','glutes','thighs','arms'].includes(k))return; const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}}); setStatus('Preset: '+pn);}}; bpRow.appendChild(b);}});

  const fBox=document.getElementById('face-sliders'), fSliders={{}};
  morphNames.forEach(k=>{{if(/(jaw|chin|cheek|nose|brow|eye_|lip_|face_)/i.test(k)) fSliders[k]=makeCleanSlider(fBox,k,k.replace(/_/g,' '),0,-1,1,0.04,pct,v=>setMorph(k,v));}});
  const fpRow=document.getElementById('face-presets');
  Object.entries(FACE_PRESETS).forEach(([pn,pv])=>{{const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{Object.entries(fSliders).forEach(([k,inp])=>{{const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}}); setStatus('Face: '+pn);}}; fpRow.appendChild(b);}});
}});

let frames=0, ft=performance.now();
const boneWP=new THREE.Vector3(), bVel=new THREE.Vector3(), bAcc=new THREE.Vector3(), physBar=document.getElementById('phys-bar');
addEventListener('resize',()=>{{cam.aspect=innerWidth/innerHeight; cam.updateProjectionMatrix(); renderer.setSize(innerWidth,innerHeight);}});
(function loop(){{
  requestAnimationFrame(loop);
  const dt=Math.min(0.05, Math.max(0.004, clock.getDelta()));
  if(mixer) mixer.update(dt);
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
  ctl.update(); renderer.render(scene,cam);
  frames++; const n=performance.now(); if(n-ft>500){{document.getElementById('fps').textContent=Math.round(frames*1000/(n-ft))+'fps'; frames=0; ft=n;}}
}})();
</script></body></html>"""


def serve_web_studio(glb_path: str | Path, *, guides_preset: str = "french_bob", open_browser: bool = True) -> None:
    """Serve the 60 FPS Three.js WebGL Studio v4."""
    glb_p = Path(glb_path).resolve()
    td = Path(tempfile.mkdtemp(prefix="cli3d_studio_"))
    shutil.copy2(glb_p, td / "model.glb")
    (td / "index.html").write_text(build_studio_html("model.glb", "[]"), encoding="utf-8")
    save_dir = glb_p.parent

    class _H(SimpleHTTPRequestHandler):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, directory=str(td), **kw)

        def do_POST(self) -> None:
            if self.path != "/save-hair":
                self.send_response(404)
                self.end_headers()
                return
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(ln).decode("utf-8"))
                out_p = save_dir / f"{glb_p.stem}.sculpt.json"
                out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                body_b = json.dumps({"ok": True, "path": str(out_p)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_b)))
                self.end_headers()
                self.wfile.write(body_b)
            except Exception as exc:
                err_b = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(err_b)

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}/index.html"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"WebGL Studio v4: {url}  (pick tool in top bar, Shift+Drag · Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)
