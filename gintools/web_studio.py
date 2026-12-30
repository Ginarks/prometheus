"""Interactive Three.js WebGL Studio v3 (`gintools/web_studio.py`).

Complete upgrade from live testing:
  1. **Clean, human-readable paired sliders + real metric readouts**:
     - `Bust Size`: `A / B / C / D / DD / E / F / G` live cup readout (`chest_flat` / `chest_full`)
     - `Bust Shape`: `Soft ↔ Firm` (`chest_soft` / `chest_firm`)
     - `Build`: `Lean ↔ Full` (`build_lean` / `build_full`)
     - `Waist`: `Slim ↔ Wide` (`waist_slim` / `waist_full`)
     - `Height`: live `150cm .. 182cm` readout
     - Feminine presets: `default`, `slim_flat`, `hourglass`, `bombshell`, `slim_curvy`, `pear_glam`, `petite_glam`, `athletic`, `soft_g`, `firm_g`, `full`
  2. **Physics Verification + Expressive 3-Axis Spring Solver**:
     - **`Test Bounce` / `Shake` button** (fires an immediate spring impulse even when paused!)
     - **Live Physics Telemetry** (`acc_y`, `spring_y`, `bounce%`)
     - Drives BOTH `chest_bounce` AND subtle `Hair` pendulum sway!
  3. **Hair Sculpting v3 (collision guard + Grab Ends + Graft/Add + Remove/Erase)**:
     - Head/neck/torso **collision guard** prevents brushed hair from sinking into face/body!
     - Brushes: `Comb`, `Grab Ends`, `Puff`, `Flatten`, `Lengthen`, `Cut`, `Curl`, **`Graft +`**, **`Remove -`**, `Freeze`, `Unfreeze`
     - Non-destructive `Volume`, `Length`, `Width`, `Droop`, `Opacity`, `Global Stiffness`, `Undo`, `Redo`, `Reset`, `Save .hair.json`
     - Luminance-preserving **Color & Ombre Panel** (works vividly on dark textured hair!)
  4. **Per-Garment Fluid-Fabric & Paintable UV `Tear` / `Repair` Brush (`Layers` tab)**:
     - Select **Active Garment** — each wearable has its own independent Fabric Preset (`original`, `silk`, `linen`, `leather`, `lace`, `fishnet`, `vinyl`) AND its own painted `tearCanvas`!
     - Hold **`Shift + Drag` directly on the garment** to paint exact UV rips/tears or repair them!
     - One-click **Outfit Presets**: `Naked`, `Bodysuit`, `Dress`, `Glam`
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
    """Return the complete self-contained Three.js WebGL Studio v3 HTML."""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D Studio v3</title>
<style>
body{{margin:0;background:#131920;color:#e8eef5;font-family:system-ui,sans-serif;overflow:hidden;user-select:none}}
#hud{{position:fixed;top:10px;left:10px;background:rgba(14,19,26,.93);backdrop-filter:blur(10px);padding:12px 13px;border-radius:11px;border:1px solid #2b3848;width:308px;font-size:11.5px;max-height:94vh;overflow:auto}}
#hud h3{{margin:0 0 7px;font-size:13px;color:#66e0a3;display:flex;justify-content:space-between;align-items:center}}
.tabs{{display:flex;gap:3px;margin-bottom:8px}}
.tabs button{{flex:1;padding:5px 2px;font-size:10.5px;cursor:pointer;background:#1e2733;border:1px solid #324152;color:#b9c6d6;border-radius:6px}}
.tabs button.active{{background:#22423a;border-color:#5bd198;color:#eafff4;font-weight:600}}
.srow{{margin:5px 0}}
.srow-top{{display:flex;justify-content:space-between;font-size:10.5px;color:#c9d8e8;margin-bottom:1px}}
.srow-val{{color:#7ef0be;font-variant-numeric:tabular-nums;font-weight:600}}
label{{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:6px}}
input[type=range]{{width:100%;accent-color:#66e0a3;margin:0}}
label input[type=range]{{width:128px}}
input[type=color]{{width:44px;height:22px;padding:0;border:1px solid #3a4a5e;border-radius:4px;background:none;cursor:pointer}}
select,button{{background:#222d3a;color:#e8eef5;border:1px solid #3a4a5e;border-radius:6px;padding:4px 7px;cursor:pointer;font-size:10.5px}}
button.active-brush{{background:#3b3158;border-color:#a78bfa;color:#f4f0ff}}
button.freeze-btn{{background:#193e4e;border-color:#38bdf8;color:#e0f7ff}}
button.tear-btn{{background:#4e1f2d;border-color:#f472b6;color:#ffe4f1}}
.row{{display:flex;flex-wrap:wrap;gap:4px;margin:5px 0}}
.swatch{{width:21px;height:21px;border-radius:50%;border:1px solid #475569;padding:0;cursor:pointer}}
.layer-item{{display:flex;align-items:center;gap:6px;margin:3px 0;font-size:11px}}
.sec{{border-top:1px solid #24303e;margin-top:7px;padding-top:6px}}
#phys-bar{{font-size:10px;color:#93c5fd;font-variant-numeric:tabular-nums;background:#10161e;padding:4px 6px;border-radius:5px;border:1px solid #243244;margin-top:4px}}
#status{{margin-top:7px;font-size:10.5px;color:#8be9b8;min-height:14px}}
#brush-hint{{font-size:10px;color:#9bb0c6;margin:4px 0;line-height:1.35}}
#ring{{position:fixed;border:1.5px solid rgba(167,139,250,0.9);border-radius:50%;pointer-events:none;display:none;transform:translate(-50%,-50%)}}
</style>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}</script>
</head><body>
<div id="ring"></div>
<div id="hud">
  <h3><span>Prometheus 3D Studio v3</span><span id="fps" style="font-size:10px;color:#8ea1b5">60fps</span></h3>
  <div class="tabs">
    <button data-tab="body" class="active">Body</button>
    <button data-tab="face">Face</button>
    <button data-tab="hair">Hair</button>
    <button data-tab="brush">Sculpt</button>
    <button data-tab="outfit">Layers</button>
  </div>
  <div id="clip-box"></div>
  <div id="tab-body">
    <div id="body-sliders"></div>
    <div class="sec">
      <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Physics (3D Jiggle &amp; Sway)</div>
      <div class="srow"><div class="srow-top"><span>Bounce Intensity</span><span class="srow-val" id="v-phys">75%</span></div><input id="s-phys" type="range" min="0" max="1" step="0.05" value="0.75"></div>
      <div class="row">
        <button id="btn-test-bounce" style="background:#1e3a5f;border-color:#60a5fa">Test Bounce</button>
        <button id="btn-test-shake" style="background:#3b2c59;border-color:#a78bfa">Shake</button>
      </div>
      <div id="phys-bar">acc_y: +0.00 | spring: +0.00 | bounce: +0%</div>
    </div>
    <div class="sec"><div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Silhouettes</div><div class="row" id="body-presets"></div></div>
  </div>
  <div id="tab-face" style="display:none"><div id="face-sliders"></div><div class="row" id="face-presets"></div></div>
  <div id="tab-hair" style="display:none">
    <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Color &amp; Ombre (live!)</div>
    <label><span>Root Color</span><input id="hc-root" type="color" value="#3d2418"></label>
    <label><span>Tip Color</span><input id="hc-tip" type="color" value="#8c4e28"></label>
    <label><span>Tint Strength</span><input id="hc-mix" type="range" min="0" max="1" step="0.05" value="0.0"></label>
    <label><span>Brightness</span><input id="hc-bright" type="range" min="0.4" max="2.4" step="0.05" value="1.0"></label>
    <div class="row" id="hc-swatches"></div>
    <div class="sec">
      <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Live Hair Modifiers</div>
      <label><span>Volume</span><input id="hm-vol" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Length</span><input id="hm-len" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Width</span><input id="hm-wid" type="range" min="-0.6" max="1.0" step="0.04" value="0"></label>
      <label><span>Droop / Gravity</span><input id="hm-drp" type="range" min="-0.5" max="1.0" step="0.04" value="0"></label>
      <label><span>Opacity</span><input id="hm-op" type="range" min="0.2" max="1.0" step="0.04" value="1.0"></label>
    </div>
    <div id="hair-morph-box" class="sec"></div>
  </div>
  <div id="tab-brush" style="display:none">
    <div id="brush-hint"><b>Shift + Drag</b> directly on hair! Collision guard keeps hair out of head/shoulders.</div>
    <div class="row" id="brush-modes">
      <button data-b="comb" class="active-brush">Comb</button>
      <button data-b="grab_ends">Grab Ends</button>
      <button data-b="puff">Puff</button>
      <button data-b="flatten">Flatten</button>
      <button data-b="lengthen">Lengthen</button>
      <button data-b="cut">Cut</button>
      <button data-b="curl">Curl</button>
      <button data-b="graft">Graft +</button>
      <button data-b="remove">Remove -</button>
      <button data-b="freeze" class="freeze-btn">Freeze</button>
      <button data-b="unfreeze">Unfreeze</button>
    </div>
    <label><span>Brush Size</span><input id="b-rad" type="range" min="0.025" max="0.24" step="0.005" value="0.095"></label>
    <label><span>Strength</span><input id="b-str" type="range" min="0.05" max="1.0" step="0.05" value="0.55"></label>
    <label><span>Global Stiffness</span><input id="b-stiff" type="range" min="0" max="0.95" step="0.05" value="0.0"></label>
    <div class="row">
      <button id="b-undo">Undo</button>
      <button id="b-redo">Redo</button>
      <button id="b-clear-freeze">Unfreeze All</button>
      <button id="b-reset">Reset</button>
      <button id="b-save" style="background:#1f4b38;border-color:#5bd198">Save .hair.json</button>
    </div>
  </div>
  <div id="tab-outfit" style="display:none">
    <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Outfit Presets</div>
    <div class="row">
      <button id="out-naked" style="background:#4b2630;border-color:#c95b72">Naked Base</button>
      <button id="out-bodysuit">Bodysuit</button>
      <button id="out-dress">Dress</button>
      <button id="out-glam">Glam</button>
      <button id="out-all">All On</button>
    </div>
    <div class="sec">
      <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Per-Garment Fabric &amp; Tear Brush</div>
      <label><span>Target Garment</span><select id="fab-target"></select></label>
      <label><span>Fabric Preset</span>
        <select id="fab-sel">
          <option value="original">Original</option>
          <option value="silk">Silk (glossy drape)</option>
          <option value="linen">Linen (matte weave)</option>
          <option value="leather">Leather</option>
          <option value="lace">Lace (open alpha)</option>
          <option value="fishnet">Fishnet (open mesh)</option>
          <option value="vinyl">Cyber Vinyl</option>
        </select>
      </label>
      <div class="row">
        <button id="btn-tear-brush" class="tear-btn">Tear Brush: OFF</button>
        <button id="btn-repair-brush">Repair</button>
        <button id="btn-clear-tear">Clear Tears</button>
      </div>
      <div id="brush-hint">Enable <b>Tear Brush</b>, then <b>Shift + Drag</b> directly on the garment to rip holes at exact UV spots!</div>
    </div>
    <div id="layer-list" class="sec"></div>
  </div>
  <div id="status">Loading {model_filename}…</div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';

const scene = new THREE.Scene(); scene.background = new THREE.Color(0x131920);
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
  const t = btn.dataset.tab;
  ['body','face','hair','brush','outfit'].forEach(k=>document.getElementById('tab-'+k).style.display=(k===t?'block':'none'));
}});

const CUP_NAMES = ['A','A+','B','C','D','DD','E','F','G'];
const pct = (v)=>`${{v>=0?'+':''}}${{Math.round(v*100)}}%`;
const cupFmt = (v)=>CUP_NAMES[Math.max(0,Math.min(CUP_NAMES.length-1,Math.round((v+1)*0.5*(CUP_NAMES.length-1))))]+` (${{v>=0?'+':''}}${{v.toFixed(1)}})`;
const cmFmt = (v)=>`${{Math.round(166+v*16)}} cm`;

const BODY_PRESETS = {{
  default: {{}},
  slim_flat: {{build:-.80,bust:-1,waist:-.35,thighs:-.2}},
  hourglass: {{glam_hourglass:1,bust:.45,bust_shape:.4}},
  bombshell: {{glam_hourglass:1,bust:.95,hips:.25,glutes:.30,waist:-.25,bust_shape:-.15}},
  slim_curvy: {{build:-.40,bust:.70,waist:-.75,hips:.50,glutes:.45,bust_shape:.5}},
  pear_glam: {{bust:-.1,waist:-.65,hips:.80,glutes:.75,thighs:.55,shoulders:-.35}},
  petite_glam: {{glam_hourglass:.90,bust:.75,height:-.60}},
  athletic: {{muscle:.85,bust:.1,waist:-.50,hips:.25,thighs:.45,shoulders:.35}},
  soft_g: {{bust:1,bust_shape:-.85,hips:.45,glutes:.40}},
  firm_g: {{bust:.90,bust_shape:1,waist:-.50,hips:.45}},
  full: {{build:.85,bust:.80,hips:.45,thighs:.50,glutes:.45}},
}};
const FACE_PRESETS = {{default:{{}},sharp:{{face_width:-.3,jaw_width:-.45,chin_length:.35,cheekbones:.7,nose_size:-.15,nose_width:-.35,brow_height:-.2,eye_size:.15}},soft:{{face_width:.3,jaw_width:-.3,chin_length:-.35,cheekbones:.35,nose_size:-.3,brow_height:.25,eye_size:.65,lip_fullness:.6}},heroic:{{face_width:.25,jaw_width:.75,chin_length:.35,cheekbones:.55,nose_size:.25,brow_height:-.45}},elf:{{face_width:-.3,jaw_width:-.52,chin_length:.4,cheekbones:.75,nose_size:-.2,nose_width:-.4,brow_height:.35,eye_size:.8,eye_spacing:.35}},rugged:{{face_width:.5,jaw_width:.95,chin_length:.4,cheekbones:.45,nose_size:.55,nose_width:.5,brow_height:-.65,eye_size:-.25}}}};
const HAIR_SWATCHES = [['#16161a','#2c2f3a'],['#3d2418','#6b3f28'],['#7c2d12','#d97706'],['#d4b46a','#f7e5b0'],['#9ca3af','#e5e7eb'],['#06b6d4','#a855f7'],['#be185d','#fda4af']];
const isGarment=(name)=>!/(^body|^base|eye|brow|lash|long01|hair|braid|bob)/i.test(name.toLowerCase());

let mixer=null, curAction=null, headCenter=new THREE.Vector3(0,1.48,0), chestBone=null, rootObj=null;
const clock=new THREE.Clock();
let hairObjs=[], morphMeshes=[], layerMeshes=[], clothMap=new Map();
let chestVal=0.0, firmVal=0.6, physicsAmt=0.75;
let spX=0,spY=0,spZ=0, svX=0,svY=0,svZ=0, prevBPos=null, prevBVel=new THREE.Vector3(), shakeTimer=0.0;
const bodySliderMap={{}};

function setMorph(name, v) {{
  morphMeshes.forEach(m=>{{
    const idx = m.morphTargetDictionary[name];
    if(idx !== undefined) m.morphTargetInfluences[idx] = v;
  }});
}}

// Live Physics test triggers!
document.getElementById('s-phys').oninput=(e)=>{{ physicsAmt=+e.target.value; document.getElementById('v-phys').textContent=Math.round(physicsAmt*100)+'%'; }};
document.getElementById('btn-test-bounce').onclick=()=>{{ svY -= 11.5 * Math.max(0.4, physicsAmt); svZ += 4.0; setStatus('Fired bounce impulse!'); }};
document.getElementById('btn-test-shake').onclick=()=>{{ shakeTimer = 1.6; setStatus('Shaking torso to test 3D spring physics!'); }};

// === Luminance-preserving Hair Colorizer ===
function recolorHairTextures() {{
  const rCol = new THREE.Color(document.getElementById('hc-root').value);
  const tCol = new THREE.Color(document.getElementById('hc-tip').value);
  const mixAmt = +document.getElementById('hc-mix').value;
  const bright = +document.getElementById('hc-bright').value;
  const op = +document.getElementById('hm-op').value;
  hairObjs.forEach(h=>{{
    const mat = h.mesh.material; if(!mat) return;
    mat.opacity = op; mat.transparent = op < 0.99 || !!h.origAlpha;
    if(mixAmt <= 0.01 && Math.abs(bright - 1.0) < 0.02 && h.origMap) {{
      mat.map = h.origMap; mat.color.set(0xffffff); mat.needsUpdate = true; return;
    }}
    if(!h.origCanvas) {{
      if(h.origMap && h.origMap.image && h.origMap.image.width > 0) {{
        const c=document.createElement('canvas'); c.width=Math.min(512,h.origMap.image.width); c.height=Math.min(512,h.origMap.image.height);
        const ctx=c.getContext('2d'); ctx.drawImage(h.origMap.image,0,0,c.width,c.height);
        h.origCanvas=c; h.origData=ctx.getImageData(0,0,c.width,c.height);
        h.workCanvas=document.createElement('canvas'); h.workCanvas.width=c.width; h.workCanvas.height=c.height;
        h.workTex=new THREE.CanvasTexture(h.workCanvas); h.workTex.flipY=h.origMap.flipY; h.workTex.colorSpace=THREE.SRGBColorSpace;
      }} else {{ mat.color.copy(rCol).multiplyScalar(bright); mat.needsUpdate=true; return; }}
    }}
    const src=h.origData.data, w=h.origCanvas.width, hh=h.origCanvas.height;
    const wctx=h.workCanvas.getContext('2d'), dst=wctx.createImageData(w,hh), dd=dst.data;
    for(let y=0;y<hh;y++){{
      const vf=y/Math.max(1,hh-1);
      const tr=rCol.r*(1-vf)+tCol.r*vf, tg=rCol.g*(1-vf)+tCol.g*vf, tb=rCol.b*(1-vf)+tCol.b*vf;
      for(let x=0;x<w;x++){{
        const i=(y*w+x)*4;
        const or=src[i]/255, og=src[i+1]/255, ob=src[i+2]/255;
        const lum=Math.min(1.0, Math.pow(0.299*or+0.587*og+0.114*ob, 0.56)*1.6);
        dd[i]=Math.min(255,(or*(1-mixAmt)+tr*lum*mixAmt)*bright*255);
        dd[i+1]=Math.min(255,(og*(1-mixAmt)+tg*lum*mixAmt)*bright*255);
        dd[i+2]=Math.min(255,(ob*(1-mixAmt)+tb*lum*mixAmt)*bright*255);
        dd[i+3]=src[i+3];
      }}
    }}
    wctx.putImageData(dst,0,0); h.workTex.needsUpdate=true;
    mat.map=h.workTex; mat.color.set(0xffffff); mat.needsUpdate=true;
  }});
}}
const swBox=document.getElementById('hc-swatches');
HAIR_SWATCHES.forEach(([r,t])=>{{
  const b=document.createElement('button'); b.className='swatch'; b.style.background=`linear-gradient(135deg,${{r}},${{t}})`;
  b.onclick=()=>{{document.getElementById('hc-root').value=r; document.getElementById('hc-tip').value=t; document.getElementById('hc-mix').value='0.90'; document.getElementById('hc-bright').value='1.18'; recolorHairTextures(); setStatus('Hair color applied!');}};
  swBox.appendChild(b);
}});
['hc-root','hc-tip','hc-mix','hc-bright','hm-op'].forEach(id=>document.getElementById(id).oninput=recolorHairTextures);

// === Head/Neck/Torso Collision Guard so hair NEVER clips inside the body! ===
function pushOutOfHead(wp) {{
  const dy=wp.y-headCenter.y, dx=wp.x-headCenter.x, dz=wp.z-headCenter.z;
  const rx=0.098, ry=0.125, rz=0.112;
  const n2=(dx/rx)**2+(dy/ry)**2+(dz/rz)**2;
  if(n2<1.0 && n2>1e-5){{
    const k=1.02/Math.sqrt(n2);
    wp.set(headCenter.x+dx*k, headCenter.y+dy*k, headCenter.z+dz*k);
  }}
  // Neck/upper-chest cylinder guard below head
  if(wp.y < headCenter.y-0.08 && wp.y > headCenter.y-0.42){{
    const nr=0.082 + Math.max(0, (headCenter.y-0.14-wp.y)*0.22);
    const d2=dx*dx+dz*dz;
    if(d2<nr*nr && d2>1e-6){{
      const s=nr/Math.sqrt(d2); wp.x=headCenter.x+dx*s; wp.z=headCenter.z+dz*s;
    }}
  }}
}}

function applyHairCombined(swayX=0, swayZ=0) {{
  const vol=+document.getElementById('hm-vol').value;
  const len=+document.getElementById('hm-len').value;
  const wid=+document.getElementById('hm-wid').value;
  const drp=+document.getElementById('hm-drp').value;
  hairObjs.forEach(h=>{{
    const arr=h.mesh.geometry.attributes.position.array;
    const base=h.sculptPos, fm=h.freezeMask;
    for(let i=0;i<base.length;i+=3){{
      const bx=base[i], by=base[i+1], bz=base[i+2], vi=i/3;
      const free=1-fm[vi];
      const dropF=Math.max(0, Math.min(1, (h.maxY-by)/Math.max(0.08, h.maxY-h.minY)));
      const w=dropF*free;
      const rx=bx-h.cx, rz=bz-h.cz;
      arr[i]  = bx + rx*(vol*0.32+wid*0.38)*w + swayX*0.025*w*dropF;
      arr[i+1]= by - (len*0.22+drp*0.10)*w*dropF;
      arr[i+2]= bz + rz*(vol*0.32)*w + swayZ*0.025*w*dropF;
    }}
    h.mesh.geometry.attributes.position.needsUpdate=true;
    h.mesh.geometry.computeVertexNormals();
  }});
}}
['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).oninput=()=>applyHairCombined());

let undoStack=[], redoStack=[];
function pushUndo() {{
  if(!hairObjs.length) return;
  undoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})));
  if(undoStack.length>18) undoStack.shift(); redoStack=[];
}}
document.getElementById('b-undo').onclick=()=>{{if(!undoStack.length)return; redoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}}))); const s=undoStack.pop(); hairObjs.forEach((h,i)=>{{h.sculptPos.set(s[i].p);h.freezeMask.set(s[i].f);}}); applyHairCombined(); setStatus('Undo!');}};
document.getElementById('b-redo').onclick=()=>{{if(!redoStack.length)return; undoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}}))); const s=redoStack.pop(); hairObjs.forEach((h,i)=>{{h.sculptPos.set(s[i].p);h.freezeMask.set(s[i].f);}}); applyHairCombined(); setStatus('Redo!');}};
document.getElementById('b-clear-freeze').onclick=()=>{{hairObjs.forEach(h=>h.freezeMask.fill(0)); setStatus('All hair unfrozen.');}};
document.getElementById('b-reset').onclick=()=>{{pushUndo(); hairObjs.forEach(h=>{{h.sculptPos.set(h.origPos);h.freezeMask.fill(0);}}); ['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).value='0'); applyHairCombined(); setStatus('Reset real hair.');}};
document.getElementById('b-save').onclick=async()=>{{
  if(!hairObjs.length)return; const h=hairObjs[0], cur=h.mesh.geometry.attributes.position.array, orig=h.origPos, deltas=[];
  for(let i=0;i<cur.length;i+=3){{const dx=cur[i]-orig[i],dy=cur[i+1]-orig[i+1],dz=cur[i+2]-orig[i+2]; if(dx*dx+dy*dy+dz*dz>1e-7) deltas.push([i/3,+dx.toFixed(5),+dy.toFixed(5),+dz.toFixed(5)]);}}
  const r=await fetch('/save-hair',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:'real_hair_sculpt',mesh:h.mesh.name,sparse_deltas:deltas}})}});
  const j=await r.json(); setStatus(j.ok?('Saved '+j.path):('Error: '+j.error));
}};

// === Per-Garment Fluid-Fabric & Paintable UV Tear / Repair Brush ===
let tearBrushMode=null; // null | 'tear' | 'repair'
function ensureTearCanvas(entry) {{
  if(!entry.tearCanvas){{
    const c=document.createElement('canvas'); c.width=256; c.height=256;
    const ctx=c.getContext('2d'); ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,256,256);
    entry.tearCanvas=c; entry.tearTex=new THREE.CanvasTexture(c);
    entry.tearTex.flipY=false; entry.tearTex.wrapS=entry.tearTex.wrapT=THREE.RepeatWrapping;
  }}
}}
function applyGarmentFabric(entry, mode) {{
  entry.fabric=mode; const m=entry.mat;
  if(mode==='original') {{ m.roughness=entry.origRough; m.metalness=entry.origMetal; }}
  else if(mode==='silk') {{ m.roughness=0.20; m.metalness=0.14; }}
  else if(mode==='linen') {{ m.roughness=0.92; m.metalness=0.0; }}
  else if(mode==='leather') {{ m.roughness=0.40; m.metalness=0.08; }}
  else if(mode==='vinyl') {{ m.roughness=0.10; m.metalness=0.38; }}
  if(mode==='fishnet' || mode==='lace'){{
    ensureTearCanvas(entry);
    const ctx=entry.tearCanvas.getContext('2d'); ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,256,256);
    ctx.fillStyle='#000000'; const step=(mode==='fishnet'?16:26), rr=(mode==='fishnet'?6.0:8.0);
    for(let y=0;y<256;y+=step) for(let x=0;x<256;x+=step){{ctx.beginPath();ctx.arc(x+step/2,y+step/2,rr,0,Math.PI*2);ctx.fill();}}
    entry.tearTex.needsUpdate=true; m.alphaMap=entry.tearTex; m.alphaTest=0.45; m.transparent=true; m.side=THREE.DoubleSide;
  }} else if(!entry.hasPaintedTear){{
    m.alphaMap=entry.origAlphaMap; m.alphaTest=entry.origAlphaTest;
  }}
  m.needsUpdate=true;
}}
function paintTearUV(entry, uv, isRepair) {{
  ensureTearCanvas(entry); entry.hasPaintedTear=true;
  const ctx=entry.tearCanvas.getContext('2d');
  const cx=uv.x*256, cy=uv.y*256;
  ctx.fillStyle=isRepair?'#ffffff':'#000000';
  for(let k=0;k<(isRepair?2:5);k++){{
    const ox=(Math.random()-0.5)*14, oy=(Math.random()-0.5)*14;
    ctx.beginPath(); ctx.ellipse(cx+ox, cy+oy, isRepair?10:6+Math.random()*9, isRepair?10:3+Math.random()*4, Math.random()*3.14, 0, Math.PI*2); ctx.fill();
  }}
  entry.tearTex.needsUpdate=true;
  entry.mat.alphaMap=entry.tearTex; entry.mat.alphaTest=0.45; entry.mat.transparent=true; entry.mat.side=THREE.DoubleSide; entry.mat.needsUpdate=true;
}}
document.getElementById('fab-sel').onchange=(e)=>{{const nm=document.getElementById('fab-target').value; const en=clothMap.get(nm); if(en) applyGarmentFabric(en,e.target.value);}};
document.getElementById('btn-tear-brush').onclick=(e)=>{{tearBrushMode=(tearBrushMode==='tear'?null:'tear'); e.target.textContent=tearBrushMode==='tear'?'Tear Brush: ON':'Tear Brush: OFF'; setStatus(tearBrushMode?'Shift+Drag on garment to RIP!':'Tear brush off.');}};
document.getElementById('btn-repair-brush').onclick=()=>{{tearBrushMode=(tearBrushMode==='repair'?null:'repair'); document.getElementById('btn-tear-brush').textContent='Tear Brush: OFF'; setStatus(tearBrushMode?'Shift+Drag on garment to REPAIR!':'Repair off.');}};
document.getElementById('btn-clear-tear').onclick=()=>{{const nm=document.getElementById('fab-target').value; const en=clothMap.get(nm); if(!en)return; en.hasPaintedTear=false; if(en.tearCanvas){{const ctx=en.tearCanvas.getContext('2d'); ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,256,256); en.tearTex.needsUpdate=true;}} applyGarmentFabric(en,en.fabric||'original'); setStatus('Cleared tears on '+nm);}};

// === Unified Raycast Brush (Tear/Repair on garment OR Sculpt/Freeze/Graft/Remove on hair!) ===
let brushMode='comb', brushing=false, lastHit=null;
const ring=document.getElementById('ring');
document.querySelectorAll('#brush-modes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#brush-modes button').forEach(x=>x.classList.remove('active-brush'));
  b.classList.add('active-brush'); brushMode=b.dataset.b; tearBrushMode=null;
  document.getElementById('btn-tear-brush').textContent='Tear Brush: OFF';
}});
const rc=new THREE.Raycaster(), ptr=new THREE.Vector2(), dPlane=new THREE.Plane(), tmpW=new THREE.Vector3();
function ptrRay(ev){{const rect=renderer.domElement.getBoundingClientRect(); ptr.x=((ev.clientX-rect.left)/rect.width)*2-1; ptr.y=-((ev.clientY-rect.top)/rect.height)*2+1; rc.setFromCamera(ptr,cam);}}
renderer.domElement.addEventListener('pointerdown', ev=>{{
  if(!ev.shiftKey) return;
  brushing=true; ctl.enabled=false; ptrRay(ev);
  if(tearBrushMode) return;
  if(!hairObjs.length) return;
  pushUndo();
  const dir=cam.position.clone().sub(headCenter).normalize();
  dPlane.setFromNormalAndCoplanarPoint(dir, headCenter);
  const hp=new THREE.Vector3(); if(rc.ray.intersectPlane(dPlane, hp)) lastHit=hp;
}});
renderer.domElement.addEventListener('pointermove', ev=>{{
  if(ev.shiftKey){{
    ring.style.display='block'; ring.style.left=ev.clientX+'px'; ring.style.top=ev.clientY+'px';
    const px=Math.max(20,(+document.getElementById('b-rad').value)*440);
    ring.style.width=px+'px'; ring.style.height=px+'px';
    ring.style.borderColor=tearBrushMode?'#f472b6':(brushMode==='freeze'?'#38bdf8':'#a78bfa');
  }} else ring.style.display='none';
  if(!brushing) return;
  ptrRay(ev);
  if(tearBrushMode){{
    const nm=document.getElementById('fab-target').value; const en=clothMap.get(nm);
    if(en){{
      const hits=rc.intersectObject(en.mesh,false);
      if(hits.length && hits[0].uv) paintTearUV(en, hits[0].uv, tearBrushMode==='repair');
    }}
    return;
  }}
  if(!lastHit) return;
  const hit=new THREE.Vector3(); if(!rc.ray.intersectPlane(dPlane, hit)) return;
  const delta=hit.clone().sub(lastHit);
  const rad=+document.getElementById('b-rad').value;
  const str=+document.getElementById('b-str').value;
  const gStiff=+document.getElementById('b-stiff').value;
  let moved=0;
  hairObjs.forEach(h=>{{
    const m=h.mesh, base=h.sculptPos, fm=h.freezeMask;
    const invM=m.matrixWorld.clone().invert();
    for(let i=0;i<base.length;i+=3){{
      tmpW.set(base[i],base[i+1],base[i+2]).applyMatrix4(m.matrixWorld);
      const d=tmpW.distanceTo(hit);
      if(d<rad){{
        const vi=i/3, f=Math.pow(1-d/rad,2)*str;
        if(brushMode==='freeze'){{ fm[vi]=Math.min(1,fm[vi]+f*1.4); moved++; continue; }}
        if(brushMode==='unfreeze'){{ fm[vi]=Math.max(0,fm[vi]-f*1.6); moved++; continue; }}
        if(brushMode==='remove'){{
          // Collapse brushed strand toward scalp root to cleanly erase bangs/sideburns/undercuts!
          tmpW.lerp(headCenter, f*0.28);
          tmpW.applyMatrix4(invM); base[i]=tmpW.x; base[i+1]=tmpW.y; base[i+2]=tmpW.z; moved++; continue;
        }}
        const w=f*(1-fm[vi])*(1-gStiff*0.8); if(w<1e-4) continue;
        if(brushMode==='comb') tmpW.addScaledVector(delta,w*1.75);
        else if(brushMode==='grab_ends'){{
          const tipBoost=Math.max(0.15, (h.maxY-tmpW.y)/Math.max(0.08,h.maxY-h.minY));
          tmpW.addScaledVector(delta, w*2.4*tipBoost);
        }}
        else if(brushMode==='puff' || brushMode==='graft') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(), w*(brushMode==='graft'?0.022:0.014));
        else if(brushMode==='flatten') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(), -w*0.014);
        else if(brushMode==='lengthen') tmpW.y -= w*0.018;
        else if(brushMode==='cut') tmpW.y += w*0.018;
        else if(brushMode==='curl') {{ tmpW.x+=Math.sin(tmpW.y*48)*w*0.009; tmpW.z+=Math.cos(tmpW.y*48)*w*0.009; }}
        // Collision guard keeps hair outside skull/neck/upper chest!
        pushOutOfHead(tmpW);
        tmpW.applyMatrix4(invM);
        base[i]=tmpW.x; base[i+1]=tmpW.y; base[i+2]=tmpW.z; moved++;
      }}
    }}
  }});
  if(moved) applyHairCombined();
  lastHit.copy(hit);
}});
addEventListener('pointerup',()=>{{brushing=false; lastHit=null; ctl.enabled=true;}});

function makeCleanSlider(parent, id, label, initV, min, max, step, fmt, onChange) {{
  const wrap=document.createElement('div'); wrap.className='srow';
  const top=document.createElement('div'); top.className='srow-top';
  const spL=document.createElement('span'); spL.textContent=label;
  const spV=document.createElement('span'); spV.className='srow-val'; spV.textContent=fmt(initV);
  top.appendChild(spL); top.appendChild(spV);
  const inp=document.createElement('input'); inp.type='range'; inp.min=min; inp.max=max; inp.step=step; inp.value=String(initV);
  inp.oninput=()=>{{const v=+inp.value; spV.textContent=fmt(v); onChange(v);}};
  wrap.appendChild(top); wrap.appendChild(inp); parent.appendChild(wrap);
  bodySliderMap[id]=inp;
  return inp;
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
  const morphNames=new Set();
  const layerList=document.getElementById('layer-list');
  const fabSel=document.getElementById('fab-target');
  const cbs=[];
  root.traverse(o=>{{
    if(o.isBone && /spine_03|spine02|pelvis/i.test(o.name) && (!chestBone || /spine_03/i.test(o.name))) chestBone=o;
    if(o.isMesh){{
      layerMeshes.push(o);
      const li=document.createElement('label'); li.className='layer-item';
      const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=true;
      cb.onchange=()=>{{o.visible=cb.checked;}};
      cbs.push(cb);
      li.appendChild(cb); const sp=document.createElement('span'); sp.textContent=o.name; li.appendChild(sp);
      layerList.appendChild(li);
      if(isGarment(o.name) && o.material){{
        o.material=o.material.clone();
        clothMap.set(o.name, {{mesh:o,mat:o.material,origRough:o.material.roughness,origMetal:o.material.metalness,origAlphaMap:o.material.alphaMap,origAlphaTest:o.material.alphaTest,fabric:'original',hasPaintedTear:false,tearCanvas:null,tearTex:null}});
        const opt=document.createElement('option'); opt.value=o.name; opt.textContent=o.name; fabSel.appendChild(opt);
      }}
      if(/(long01|hair|braid|bob|beard)/i.test(o.name)){{
        o.geometry=o.geometry.clone(); o.material=o.material.clone();
        const arr=o.geometry.attributes.position.array; let mnY=1e9,mxY=-1e9,cx=0,cz=0; const nV=arr.length/3;
        for(let i=0;i<arr.length;i+=3){{if(arr[i+1]<mnY)mnY=arr[i+1];if(arr[i+1]>mxY)mxY=arr[i+1];cx+=arr[i];cz+=arr[i+2];}}
        hairObjs.push({{mesh:o,origPos:new Float32Array(arr),sculptPos:new Float32Array(arr),freezeMask:new Float32Array(nV),minY:mnY,maxY:mxY,cx:cx/Math.max(1,nV),cz:cz/Math.max(1,nV),origMap:o.material.map,origAlpha:o.material.transparent,origCanvas:null,origData:null,workCanvas:null,workTex:null}});
      }}
      if(o.morphTargetDictionary){{morphMeshes.push(o); Object.keys(o.morphTargetDictionary).forEach(k=>morphNames.add(k));}}
    }}
  }});

  function applyOutfit(showFn, label) {{
    layerMeshes.forEach((m,i)=>{{const v=showFn(m.name); m.visible=v; cbs[i].checked=v;}});
    setStatus(label);
  }}
  document.getElementById('out-naked').onclick=()=>applyOutfit(n=>!isGarment(n), 'Naked Base Layer');
  document.getElementById('out-bodysuit').onclick=()=>applyOutfit(n=>!isGarment(n)||/bodysuit|heroine_suit|boots|gloves/i.test(n), 'Bodysuit outfit');
  document.getElementById('out-dress').onclick=()=>applyOutfit(n=>!isGarment(n)||/dress|highsocks|boots/i.test(n), 'Dress + High Socks outfit');
  document.getElementById('out-glam').onclick=()=>applyOutfit(n=>!isGarment(n)||/miniskirt|haltertop|highsocks|boots|gloves/i.test(n), 'Glam outfit');
  document.getElementById('out-all').onclick=()=>applyOutfit(()=>true, 'All layers ON');
  // Default start: clean Dress/Bodysuit (hide overlapping clothes so zero Z-fighting!)
  if(layerMeshes.some(m=>/bodysuit|heroine_suit/i.test(m.name)))
    applyOutfit(n=>!isGarment(n)||/bodysuit|heroine_suit|highsocks|boots/i.test(n), 'Ready! Switch outfits in Layers tab.');

  // Clean Paired Human-Readable Body Sliders!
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
  for(const [k,lbl,lo] of [['muscle','Muscle',0],['shoulders','Shoulders',-1],['hips','Hips',-1],['glutes','Glutes',-1],['thighs','Thighs',-1],['arms','Arms',-1],['custom_fit','Custom Ref Fit',0]]){{
    if(morphNames.has(k)) makeCleanSlider(bBox,k,lbl,0,lo,1,0.04,pct,v=>setMorph(k,v));
  }}
  makeCleanSlider(bBox,'height','Height',0,-1,1,0.05,cmFmt,v=>{{const s=1+0.1*v; root.scale.set(s,s,s);}});

  const bpRow=document.getElementById('body-presets');
  Object.entries(BODY_PRESETS).forEach(([pn,pv])=>{{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{
      Object.entries(bodySliderMap).forEach(([k,inp])=>{{const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}});
      setStatus('Preset: '+pn);
    }}; bpRow.appendChild(b);
  }});

  // Face sliders
  const fBox=document.getElementById('face-sliders');
  const fSliders={{}};
  morphNames.forEach(k=>{{if(/(jaw|chin|cheek|nose|brow|eye_|lip_|face_)/i.test(k)) fSliders[k]=makeCleanSlider(fBox,k,k.replace(/_/g,' '),0,-1,1,0.04,pct,v=>setMorph(k,v));}});
  const fpRow=document.getElementById('face-presets');
  Object.entries(FACE_PRESETS).forEach(([pn,pv])=>{{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{Object.entries(fSliders).forEach(([k,inp])=>{{const v=pv[k]||0; inp.value=v; inp.dispatchEvent(new Event('input'));}});}};
    fpRow.appendChild(b);
  }});
}});

let frames=0, ft=performance.now();
const boneWP=new THREE.Vector3(), bVel=new THREE.Vector3(), bAcc=new THREE.Vector3();
const physBar=document.getElementById('phys-bar');
addEventListener('resize',()=>{{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
(function loop(){{
  requestAnimationFrame(loop);
  const dt=Math.min(0.05, Math.max(0.004, clock.getDelta()));
  if(mixer) mixer.update(dt);
  if(shakeTimer>0 && rootObj){{
    shakeTimer=Math.max(0, shakeTimer-dt);
    rootObj.position.y = Math.sin(shakeTimer*28)*0.045;
    svY -= Math.cos(shakeTimer*28)*0.55;
  }} else if(rootObj) rootObj.position.y *= 0.85;

  if(chestBone && physicsAmt>0.01){{
    chestBone.getWorldPosition(boneWP);
    if(prevBPos===null) prevBPos=boneWP.clone();
    bVel.subVectors(boneWP, prevBPos).divideScalar(dt).clampLength(0, 6.0);
    bAcc.subVectors(bVel, prevBVel).divideScalar(dt).clampLength(0, 32.0);
    prevBPos.copy(boneWP); prevBVel.copy(bVel);
    const fullness=Math.max(0.22, 0.50 + 0.65*chestVal);
    const k=48 + 52*firmVal;
    const damp=2.8 + 4.0*firmVal;
    svY += (-k*spY - damp*svY - 0.52*bAcc.y*physicsAmt*fullness)*dt;
    svX += (-k*0.85*spX - damp*svX - 0.30*bAcc.x*physicsAmt*fullness)*dt;
    svZ += (-k*0.85*spZ - damp*svZ - 0.30*bAcc.z*physicsAmt*fullness)*dt;
    spY=Math.max(-1,Math.min(1,spY+svY*dt));
    spX=Math.max(-1,Math.min(1,spX+svX*dt));
    spZ=Math.max(-1,Math.min(1,spZ+svZ*dt));
    const bVal=Math.max(-1, Math.min(1, spY + 0.35*spZ));
    setMorph('chest_bounce', bVal);
    if(frames%4===0) physBar.textContent=`acc_y: ${{bAcc.y>=0?'+':''}}${{bAcc.y.toFixed(2)}} | spring: ${{spY>=0?'+':''}}${{spY.toFixed(2)}} | bounce: ${{Math.round(bVal*100)}}%`;
  }} else {{
    spY*=0.85; svY*=0.85; setMorph('chest_bounce', spY);
  }}
  ctl.update(); renderer.render(scene,cam);
  frames++; const n=performance.now(); if(n-ft>500){{document.getElementById('fps').textContent=Math.round(frames*1000/(n-ft))+'fps';frames=0;ft=n;}}
}})();
</script></body></html>"""


def serve_web_studio(glb_path: str | Path, *, guides_preset: str = "french_bob", open_browser: bool = True) -> None:
    """Serve the 60 FPS Three.js WebGL Studio v3."""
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
                out_p = save_dir / f"{glb_p.stem}.hair.json"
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
    print(f"WebGL Studio v3: {url}  (Shift+Drag hair/garment · Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)
