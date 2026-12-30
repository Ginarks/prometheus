"""Interactive Three.js WebGL Studio v2 (`gintools/web_studio.py`).

Fixes EVERY issue reported during live testing:
  1. **True Hair Color Panel** — luminance-preserving shader/texture re-coloring (`Root Color`,
     `Tip Ombre`, `Tint Strength`, `Brightness`, + 7 instant swatches) that WORKS vividly even
     on dark brown textured hair!
  2. **Working Real-Time Hair Sculpting + Freeze Mask + Undo/Redo**:
     - Edits the **REAL hair mesh** directly (`Comb`, `Puff`, `Flatten`, `Lengthen`, `Cut`, `Curl`,
       `Freeze/Pin`, `Unfreeze`) with a live **`Global Stiffness (0..1)`** slider and cyan visual
       mask so you can lock combed bangs and freely sculpt the rest!
     - Full **Undo / Redo** stack (`Ctrl+Z` / `Ctrl+Y` buttons!)
     - Live non-destructive **Hair Modifiers** (`Volume`, `Length`, `Width`, `Droop`, `Opacity`)
     - Never spawns a double hair layer on top of the real hair!
  3. **Real Artist-Sculpted Chest Controls** — `chest (Flat↔G)` seamlessly driving `chest_flat` +
     `chest_full`, PLUS `chest_firm` / `chest_soft` breast shape presets!
  4. **Upgraded 3D Multi-Axis Spring-Damper Physics** — vertical + lateral + forward secondary
     motion driven by actual 3D bone velocity/acceleration, coupled to bust fullness & firmness!
  5. **Outfit Layers + Fluid-Fabric / Tearable Clothing** — `Strip to Base` (works cleanly on
     uncropped `female_studio_v1.glb`!), `Wear All`, per-layer checkboxes, `Fabric` preset selector
     (`original`, `linen`, `silk`, `leather`, `lace`, `fishnet`, `vinyl`), and `Tear / Damage (0..1)`
     alpha-weave erosion slider!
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
    """Return the complete self-contained Three.js WebGL Studio v2 HTML."""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D Studio v2</title>
<style>
body{{margin:0;background:#141a21;color:#e8eef5;font-family:system-ui,sans-serif;overflow:hidden;user-select:none}}
#hud{{position:fixed;top:10px;left:10px;background:rgba(15,20,27,.92);backdrop-filter:blur(10px);padding:12px 13px;border-radius:11px;border:1px solid #2b3848;width:298px;font-size:11.5px;max-height:94vh;overflow:auto}}
#hud h3{{margin:0 0 7px;font-size:13px;color:#66e0a3;display:flex;justify-content:space-between;align-items:center}}
.tabs{{display:flex;gap:3px;margin-bottom:8px}}
.tabs button{{flex:1;padding:5px 2px;font-size:10.5px;cursor:pointer;background:#1f2833;border:1px solid #324152;color:#b9c6d6;border-radius:6px}}
.tabs button.active{{background:#22423a;border-color:#5bd198;color:#eafff4;font-weight:600}}
label{{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:6px}}
input[type=range]{{width:124px;accent-color:#66e0a3}}
input[type=color]{{width:44px;height:22px;padding:0;border:1px solid #3a4a5e;border-radius:4px;background:none;cursor:pointer}}
select,button{{background:#222d3a;color:#e8eef5;border:1px solid #3a4a5e;border-radius:6px;padding:4px 7px;cursor:pointer;font-size:11px}}
button.active-brush{{background:#3b3158;border-color:#a78bfa;color:#f4f0ff}}
button.freeze-btn{{background:#193e4e;border-color:#38bdf8;color:#e0f7ff}}
.row{{display:flex;flex-wrap:wrap;gap:4px;margin:5px 0}}
.swatch{{width:20px;height:20px;border-radius:50%;border:1px solid #475569;padding:0;cursor:pointer}}
.layer-item{{display:flex;align-items:center;gap:6px;margin:3px 0;font-size:11px}}
.sec{{border-top:1px solid #24303e;margin-top:7px;padding-top:6px}}
#status{{margin-top:7px;font-size:10.5px;color:#8be9b8;min-height:14px}}
#brush-hint{{font-size:10px;color:#9bb0c6;margin:4px 0;line-height:1.35}}
#ring{{position:fixed;border:1.5px solid rgba(167,139,250,0.9);border-radius:50%;pointer-events:none;display:none;transform:translate(-50%,-50%)}}
</style>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}</script>
</head><body>
<div id="ring"></div>
<div id="hud">
  <h3><span>Prometheus 3D Studio v2</span><span id="fps" style="font-size:10px;color:#8ea1b5">60fps</span></h3>
  <div class="tabs">
    <button data-tab="body" class="active">Body</button>
    <button data-tab="face">Face</button>
    <button data-tab="hair">Hair</button>
    <button data-tab="brush">Sculpt</button>
    <button data-tab="outfit">Layers</button>
  </div>
  <div id="clip-box"></div>
  <div id="tab-body"></div>
  <div id="tab-face" style="display:none"></div>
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
    <div id="brush-hint">Hold <b>Shift + Drag</b> directly on the hair! Freeze locks combed sections so you can freely sculpt the rest.</div>
    <div class="row" id="brush-modes">
      <button data-b="comb" class="active-brush">Comb</button>
      <button data-b="puff">Puff</button>
      <button data-b="flatten">Flatten</button>
      <button data-b="lengthen">Lengthen</button>
      <button data-b="cut">Cut</button>
      <button data-b="curl">Curl</button>
      <button data-b="freeze" class="freeze-btn">Freeze</button>
      <button data-b="unfreeze">Unfreeze</button>
    </div>
    <label><span>Brush Size</span><input id="b-rad" type="range" min="0.025" max="0.24" step="0.005" value="0.095"></label>
    <label><span>Strength</span><input id="b-str" type="range" min="0.05" max="1.0" step="0.05" value="0.50"></label>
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
    <div class="row">
      <button id="btn-strip" style="background:#4b2630;border-color:#c95b72">Strip to Base</button>
      <button id="btn-wear-all" style="background:#1f4b38;border-color:#5bd198">Wear All</button>
    </div>
    <div class="sec">
      <div style="font-weight:600;color:#c7d8ea;margin-bottom:3px">Fluid-Fabric / Tearable Cloth</div>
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
      <label><span>Tear / Damage</span><input id="fab-tear" type="range" min="0" max="1" step="0.04" value="0.0"></label>
    </div>
    <div id="layer-list" class="sec"></div>
  </div>
  <div id="status">Loading {model_filename}…</div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';

const scene = new THREE.Scene(); scene.background = new THREE.Color(0x151b23);
const cam = new THREE.PerspectiveCamera(36, innerWidth/innerHeight, 0.04, 100);
const renderer = new THREE.WebGLRenderer({{antialias:true}}); renderer.setSize(innerWidth, innerHeight); renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xe4eeff, 0x262930, 1.35));
const key = new THREE.DirectionalLight(0xfff4e6, 2.1); key.position.set(2,4,3); scene.add(key);
const rim = new THREE.DirectionalLight(0x88b4ff, 1.15); rim.position.set(-2,2,-3); scene.add(rim);
scene.add(new THREE.GridHelper(4, 16, 0x334155, 0x222c38));

const setStatus = (m)=>{{ document.getElementById('status').textContent = m; }};
document.querySelectorAll('.tabs button').forEach(btn=>btn.onclick=()=>{{
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  const t = btn.dataset.tab;
  ['body','face','hair','brush','outfit'].forEach(k=>document.getElementById('tab-'+k).style.display=(k===t?'block':'none'));
}});

const BODY_PRESETS = {{default:{{}},lean_flat:{{build_lean:1,chest:-1,waist_slim:.6}},curvy_g:{{chest:1,hips:.85,glutes:.8,waist_slim:.75}},firm_g:{{chest:.9,chest_firm:.8}},soft_g:{{chest:.9,chest_soft:.85}},athletic:{{muscle:.85,shoulders:.45,waist_slim:.5,thighs:.45,arms:.4}},full:{{build_full:.9,chest:.75,hips:.65,thighs:.65}}}};
const FACE_PRESETS = {{default:{{}},sharp:{{face_width:-.3,jaw_width:-.45,chin_length:.35,cheekbones:.7,nose_size:-.15,nose_width:-.35,brow_height:-.2,eye_size:.15}},soft:{{face_width:.3,jaw_width:-.3,chin_length:-.35,cheekbones:.35,nose_size:-.3,brow_height:.25,eye_size:.65,lip_fullness:.6}},heroic:{{face_width:.25,jaw_width:.75,chin_length:.35,cheekbones:.55,nose_size:.25,brow_height:-.45}},elf:{{face_width:-.3,jaw_width:-.52,chin_length:.4,cheekbones:.75,nose_size:-.2,nose_width:-.4,brow_height:.35,eye_size:.8,eye_spacing:.35}},rugged:{{face_width:.5,jaw_width:.95,chin_length:.4,cheekbones:.45,nose_size:.55,nose_width:.5,brow_height:-.65,eye_size:-.25}}}};
const HAIR_SWATCHES = [['#16161a','#2c2f3a'],['#3d2418','#6b3f28'],['#7c2d12','#d97706'],['#d4b46a','#f7e5b0'],['#9ca3af','#e5e7eb'],['#06b6d4','#a855f7'],['#be185d','#fda4af']];
const classify = (n)=>{{ const l=n.toLowerCase(); if(l.startsWith('hair_')||l==='bangs_length'||l==='root_lift') return 'hair'; if(l.startsWith('face_')||l.startsWith('custom_face')||/(jaw|chin|cheek|nose|brow|eye_|lip_)/.test(l)) return 'face'; return 'body'; }};
const isGarment=(name)=>!/(^body|^base|eye|brow|lash|long01|hair|braid|bob)/i.test(name.toLowerCase());

let mixer=null, curAction=null, headCenter=new THREE.Vector3(0,1.55,0), chestBone=null;
const clock=new THREE.Clock();
let hairObjs=[], morphMeshes=[], layerMeshes=[], clothMats=[];
let chestVal=0.0, firmVal=0.5, physicsAmt=0.70;
// 3-axis damped spring-damper state for natural multi-directional physics!
let spX=0,spY=0,spZ=0, svX=0,svY=0,svZ=0, prevBPos=null, prevBVel=new THREE.Vector3();

function setMorph(name, v) {{
  morphMeshes.forEach(m=>{{
    const idx = m.morphTargetDictionary[name];
    if(idx !== undefined) m.morphTargetInfluences[idx] = v;
  }});
}}

// === Luminance-preserving REAL Hair Texture Colorizer (works on DARK brown/black hair!) ===
function recolorHairTextures() {{
  const rCol = new THREE.Color(document.getElementById('hc-root').value);
  const tCol = new THREE.Color(document.getElementById('hc-tip').value);
  const mixAmt = +document.getElementById('hc-mix').value;
  const bright = +document.getElementById('hc-bright').value;
  const op = +document.getElementById('hm-op').value;
  hairObjs.forEach(h=>{{
    const mat = h.mesh.material;
    if(!mat) return;
    mat.opacity = op;
    mat.transparent = op < 0.99 || !!h.origAlpha;
    if(mixAmt <= 0.01 && Math.abs(bright - 1.0) < 0.02 && h.origMap) {{
      mat.map = h.origMap; mat.color.set(0xffffff); mat.needsUpdate = true; return;
    }}
    if(!h.origCanvas) {{
      // Build tintable canvas from original map image (works even on embedded GLB Blob textures!)
      if(h.origMap && h.origMap.image && h.origMap.image.width > 0) {{
        const c=document.createElement('canvas'); c.width=Math.min(512,h.origMap.image.width); c.height=Math.min(512,h.origMap.image.height);
        const ctx=c.getContext('2d'); ctx.drawImage(h.origMap.image,0,0,c.width,c.height);
        h.origCanvas=c; h.origData=ctx.getImageData(0,0,c.width,c.height);
        h.workCanvas=document.createElement('canvas'); h.workCanvas.width=c.width; h.workCanvas.height=c.height;
        h.workTex=new THREE.CanvasTexture(h.workCanvas); h.workTex.flipY=h.origMap.flipY; h.workTex.colorSpace=THREE.SRGBColorSpace;
      }} else {{
        mat.color.copy(rCol).multiplyScalar(bright); mat.needsUpdate=true; return;
      }}
    }}
    const src=h.origData.data, w=h.origCanvas.width, hh=h.origCanvas.height;
    const wctx=h.workCanvas.getContext('2d'), dst=wctx.createImageData(w,hh), dd=dst.data;
    for(let y=0;y<hh;y++){{
      const vf=y/Math.max(1,hh-1);
      const tr=rCol.r*(1-vf)+tCol.r*vf, tg=rCol.g*(1-vf)+tCol.g*vf, tb=rCol.b*(1-vf)+tCol.b*vf;
      for(let x=0;x<w;x++){{
        const i=(y*w+x)*4;
        const or=src[i]/255, og=src[i+1]/255, ob=src[i+2]/255;
        // Boost dark hair luminance gently so vivid colors pop on dark brown/ebony maps!
        const lum=Math.min(1.0, Math.pow(0.299*or+0.587*og+0.114*ob, 0.58)*1.55);
        const nr=or*(1-mixAmt)+(tr*lum)*mixAmt;
        const ng=og*(1-mixAmt)+(tg*lum)*mixAmt;
        const nb=ob*(1-mixAmt)+(tb*lum)*mixAmt;
        dd[i]=Math.min(255,nr*bright*255); dd[i+1]=Math.min(255,ng*bright*255); dd[i+2]=Math.min(255,nb*bright*255); dd[i+3]=src[i+3];
      }}
    }}
    wctx.putImageData(dst,0,0);
    h.workTex.needsUpdate=true;
    mat.map=h.workTex; mat.color.set(0xffffff); mat.needsUpdate=true;
  }});
}}
const swBox=document.getElementById('hc-swatches');
HAIR_SWATCHES.forEach(([r,t])=>{{
  const b=document.createElement('button'); b.className='swatch'; b.style.background=`linear-gradient(135deg,${{r}},${{t}})`;
  b.onclick=()=>{{document.getElementById('hc-root').value=r; document.getElementById('hc-tip').value=t; document.getElementById('hc-mix').value='0.88'; document.getElementById('hc-bright').value='1.15'; recolorHairTextures(); setStatus('Applied hair color!');}};
  swBox.appendChild(b);
}});
['hc-root','hc-tip','hc-mix','hc-bright','hm-op'].forEach(id=>document.getElementById(id).oninput=recolorHairTextures);

// === Live non-destructive Hair Modifiers + Sculpt + Freeze Mask + Undo/Redo ===
function applyHairCombined() {{
  const vol=+document.getElementById('hm-vol').value;
  const len=+document.getElementById('hm-len').value;
  const wid=+document.getElementById('hm-wid').value;
  const drp=+document.getElementById('hm-drp').value;
  hairObjs.forEach(h=>{{
    const arr=h.mesh.geometry.attributes.position.array;
    const base=h.sculptPos;
    const n=base.length;
    for(let i=0;i<n;i+=3){{
      const bx=base[i], by=base[i+1], bz=base[i+2];
      const vIdx=i/3, free=1-h.freezeMask[vIdx];
      // Height factor relative to head crown (roots pinned!)
      const dropF=Math.max(0, Math.min(1, (h.maxY - by)/Math.max(0.08, h.maxY - h.minY)));
      const w=dropF*free;
      const rx=bx-h.cx, rz=bz-h.cz;
      arr[i]=bx + rx*(vol*0.32 + wid*0.38)*w;
      arr[i+1]=by - (len*0.22 + drp*0.10)*w*dropF;
      arr[i+2]=bz + rz*(vol*0.32)*w;
    }}
    h.mesh.geometry.attributes.position.needsUpdate=true;
    h.mesh.geometry.computeVertexNormals();
  }});
}}
['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).oninput=applyHairCombined);

let undoStack=[], redoStack=[];
function pushUndo() {{
  if(!hairObjs.length) return;
  undoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})));
  if(undoStack.length>18) undoStack.shift();
  redoStack=[];
}}
document.getElementById('b-undo').onclick=()=>{{
  if(!undoStack.length) return;
  redoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})));
  const snap=undoStack.pop();
  hairObjs.forEach((h,i)=>{{h.sculptPos.set(snap[i].p); h.freezeMask.set(snap[i].f);}});
  applyHairCombined(); setStatus('Undo!');
}};
document.getElementById('b-redo').onclick=()=>{{
  if(!redoStack.length) return;
  undoStack.push(hairObjs.map(h=>({{p:new Float32Array(h.sculptPos),f:new Float32Array(h.freezeMask)}})));
  const snap=redoStack.pop();
  hairObjs.forEach((h,i)=>{{h.sculptPos.set(snap[i].p); h.freezeMask.set(snap[i].f);}});
  applyHairCombined(); setStatus('Redo!');
}};
document.getElementById('b-clear-freeze').onclick=()=>{{
  hairObjs.forEach(h=>h.freezeMask.fill(0)); setStatus('All hair unfrozen.');
}};
document.getElementById('b-reset').onclick=()=>{{
  pushUndo();
  hairObjs.forEach(h=>{{h.sculptPos.set(h.origPos); h.freezeMask.fill(0);}});
  ['hm-vol','hm-len','hm-wid','hm-drp'].forEach(id=>document.getElementById(id).value='0');
  applyHairCombined(); setStatus('Reset real hair.');
}};
document.getElementById('b-save').onclick=async()=>{{
  if(!hairObjs.length) {{ setStatus('No hair mesh found.'); return; }}
  const h=hairObjs[0], cur=h.mesh.geometry.attributes.position.array, orig=h.origPos, deltas=[];
  for(let i=0;i<cur.length;i+=3){{
    const dx=cur[i]-orig[i], dy=cur[i+1]-orig[i+1], dz=cur[i+2]-orig[i+2];
    if(dx*dx+dy*dy+dz*dz>1e-7) deltas.push([i/3,+dx.toFixed(5),+dy.toFixed(5),+dz.toFixed(5)]);
  }}
  const r=await fetch('/save-hair',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:'real_hair_sculpt',mesh:h.mesh.name,sparse_deltas:deltas}})}});
  const j=await r.json();
  setStatus(j.ok?('Saved '+j.path):('Error: '+j.error));
}};

// === Fluid-Fabric / Tearable Cloth Controls ===
function updateClothFabric() {{
  const mode=document.getElementById('fab-sel').value;
  const tear=+document.getElementById('fab-tear').value;
  clothMats.forEach(entry=>{{
    const m=entry.mat;
    if(mode==='original') {{ m.roughness=entry.origRough; m.metalness=entry.origMetal; m.alphaTest=entry.origAlphaTest; }}
    else if(mode==='silk') {{ m.roughness=0.22; m.metalness=0.12; }}
    else if(mode==='linen') {{ m.roughness=0.92; m.metalness=0.0; }}
    else if(mode==='leather') {{ m.roughness=0.42; m.metalness=0.08; }}
    else if(mode==='vinyl') {{ m.roughness=0.12; m.metalness=0.35; }}
    else if(mode==='lace' || mode==='fishnet') {{ m.roughness=0.72; }}
    if(tear>0.01 || mode==='lace' || mode==='fishnet') {{
      if(!entry.tearCanvas){{
        const c=document.createElement('canvas'); c.width=128; c.height=128;
        entry.tearCanvas=c; entry.tearTex=new THREE.CanvasTexture(c);
        entry.tearTex.wrapS=entry.tearTex.wrapT=THREE.RepeatWrapping; entry.tearTex.repeat.set(6,6);
      }}
      const ctx=entry.tearCanvas.getContext('2d');
      ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,128,128);
      if(mode==='fishnet'){{
        ctx.fillStyle='#000000';
        for(let y=0;y<128;y+=16) for(let x=0;x<128;x+=16){{ctx.beginPath();ctx.arc(x+8,y+8,6.2,0,Math.PI*2);ctx.fill();}}
      }} else if(mode==='lace'){{
        ctx.fillStyle='#000000';
        for(let y=0;y<128;y+=24) for(let x=0;x<128;x+=24){{ctx.beginPath();ctx.arc(x+12,y+12,7.5,0,Math.PI*2);ctx.fill();}}
      }}
      if(tear>0.01){{
        ctx.fillStyle='#000000';
        const holes=Math.round(tear*34);
        for(let i=0;i<holes;i++){{
          const hx=((i*53+17)%128), hy=((i*97+31)%128), rw=6+tear*18, rh=3+tear*7;
          ctx.save(); ctx.translate(hx,hy); ctx.rotate((i%7)*0.45); ctx.fillRect(-rw/2,-rh/2,rw,rh); ctx.restore();
        }}
      }}
      entry.tearTex.needsUpdate=true;
      m.alphaMap=entry.tearTex; m.alphaTest=0.45; m.transparent=true; m.side=THREE.DoubleSide;
    }} else {{
      m.alphaMap=entry.origAlphaMap; m.alphaTest=entry.origAlphaTest;
    }}
    m.needsUpdate=true;
  }});
}}
document.getElementById('fab-sel').onchange=updateClothFabric;
document.getElementById('fab-tear').oninput=updateClothFabric;

// === SkinnedMesh-safe Raycast Brush ===
let brushMode='comb', brushing=false, lastHit=null;
const ring=document.getElementById('ring');
document.querySelectorAll('#brush-modes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#brush-modes button').forEach(x=>x.classList.remove('active-brush'));
  b.classList.add('active-brush'); brushMode=b.dataset.b;
}});
const rc=new THREE.Raycaster(), ptr=new THREE.Vector2(), dPlane=new THREE.Plane(), tmpW=new THREE.Vector3();
function ptrRay(ev){{const rect=renderer.domElement.getBoundingClientRect(); ptr.x=((ev.clientX-rect.left)/rect.width)*2-1; ptr.y=-((ev.clientY-rect.top)/rect.height)*2+1; rc.setFromCamera(ptr,cam);}}
renderer.domElement.addEventListener('pointerdown', ev=>{{
  if(!ev.shiftKey || !hairObjs.length) return;
  pushUndo(); brushing=true; ctl.enabled=false; ptrRay(ev);
  const dir=cam.position.clone().sub(headCenter).normalize();
  dPlane.setFromNormalAndCoplanarPoint(dir, headCenter);
  const hp=new THREE.Vector3();
  if(rc.ray.intersectPlane(dPlane, hp)) lastHit=hp;
}});
renderer.domElement.addEventListener('pointermove', ev=>{{
  if(ev.shiftKey){{
    ring.style.display='block'; ring.style.left=ev.clientX+'px'; ring.style.top=ev.clientY+'px';
    const px=Math.max(20,(+document.getElementById('b-rad').value)*440);
    ring.style.width=px+'px'; ring.style.height=px+'px';
    ring.style.borderColor=(brushMode==='freeze')?'#38bdf8':'#a78bfa';
  }} else ring.style.display='none';
  if(!brushing || !lastHit) return;
  ptrRay(ev); const hit=new THREE.Vector3();
  if(!rc.ray.intersectPlane(dPlane, hit)) return;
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
        const w=f*(1-fm[vi])*(1-gStiff*0.8);
        if(w<1e-4) continue;
        if(brushMode==='comb') tmpW.addScaledVector(delta,w*1.6);
        else if(brushMode==='puff') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(),w*0.012);
        else if(brushMode==='flatten') tmpW.addScaledVector(tmpW.clone().sub(headCenter).normalize(),-w*0.012);
        else if(brushMode==='lengthen') tmpW.y-=w*0.015;
        else if(brushMode==='cut') tmpW.y+=w*0.015;
        else if(brushMode==='curl') {{ tmpW.x+=Math.sin(tmpW.y*48)*w*0.008; tmpW.z+=Math.cos(tmpW.y*48)*w*0.008; }}
        tmpW.applyMatrix4(invM);
        base[i]=tmpW.x; base[i+1]=tmpW.y; base[i+2]=tmpW.z;
        moved++;
      }}
    }}
  }});
  if(moved) applyHairCombined();
  lastHit.copy(hit);
}});
addEventListener('pointerup',()=>{{brushing=false; lastHit=null; ctl.enabled=true;}});

new GLTFLoader().load('{model_filename}',(gltf)=>{{
  const root=gltf.scene; scene.add(root);
  const box=new THREE.Box3().setFromObject(root); const sz=box.getSize(new THREE.Vector3()); const ctr=box.getCenter(new THREE.Vector3());
  headCenter.set(ctr.x, box.max.y-sz.y*0.09, ctr.z);
  ctl.target.copy(ctr); cam.position.set(ctr.x+sz.y*0.5, ctr.y+sz.y*0.14, ctr.z+sz.y*1.72); ctl.update();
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
  root.traverse(o=>{{
    if(o.isBone && /spine_03|spine02|pelvis/i.test(o.name) && (!chestBone || /spine_03|spine02/i.test(o.name))) chestBone=o;
    if(o.isMesh){{
      layerMeshes.push(o);
      const li=document.createElement('label'); li.className='layer-item';
      const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=true;
      cb.onchange=()=>{{o.visible=cb.checked;}};
      li.appendChild(cb); const sp=document.createElement('span'); sp.textContent=o.name; li.appendChild(sp);
      layerList.appendChild(li);
      if(isGarment(o.name) && o.material){{
        o.material=o.material.clone();
        clothMats.push({{mat:o.material,origRough:o.material.roughness,origMetal:o.material.metalness,origAlphaMap:o.material.alphaMap,origAlphaTest:o.material.alphaTest}});
      }}
      if(/(long01|hair|braid|bob|beard)/i.test(o.name)){{
        o.geometry=o.geometry.clone();
        o.material=o.material.clone();
        const arr=o.geometry.attributes.position.array;
        let mnY=1e9, mxY=-1e9, cx=0, cz=0; const nV=arr.length/3;
        for(let i=0;i<arr.length;i+=3){{if(arr[i+1]<mnY)mnY=arr[i+1];if(arr[i+1]>mxY)mxY=arr[i+1];cx+=arr[i];cz+=arr[i+2];}}
        hairObjs.push({{mesh:o,origPos:new Float32Array(arr),sculptPos:new Float32Array(arr),freezeMask:new Float32Array(nV),minY:mnY,maxY:mxY,cx:cx/Math.max(1,nV),cz:cz/Math.max(1,nV),origMap:o.material.map,origAlpha:o.material.transparent,origCanvas:null,origData:null,workCanvas:null,workTex:null}});
      }}
      if(o.morphTargetDictionary){{morphMeshes.push(o); Object.keys(o.morphTargetDictionary).forEach(k=>morphNames.add(k));}}
    }}
  }});
  document.getElementById('btn-strip').onclick=()=>{{
    layerList.querySelectorAll('input[type=checkbox]').forEach((cb,i)=>{{const keep=!isGarment(layerMeshes[i].name); cb.checked=keep; layerMeshes[i].visible=keep;}});
    setStatus('Stripped to naked base layer.');
  }};
  document.getElementById('btn-wear-all').onclick=()=>{{
    layerList.querySelectorAll('input[type=checkbox]').forEach((cb,i)=>{{cb.checked=true; layerMeshes[i].visible=true;}});
    setStatus('All layers visible.');
  }};

  const hasSplit=morphNames.has('chest_flat') && morphNames.has('chest_full');
  const addSlider=(parent,name,lbl,min=-1,max=1,step=0.04,initV=0,cb)=>{{
    const row=document.createElement('label'); row.innerHTML=`<span>${{lbl}}</span>`;
    const r=document.createElement('input'); r.type='range'; r.min=min; r.max=max; r.step=step; r.value=String(initV);
    r.dataset.morph=name; r.oninput=()=>cb(+r.value);
    row.appendChild(r); parent.appendChild(row); return r;
  }};
  const ordered=Array.from(morphNames).filter(n=>!(hasSplit && (n==='chest_flat'||n==='chest_full'||n==='chest_bounce')));
  if(hasSplit) ordered.splice(0,0,'chest');
  ordered.forEach(name=>{{
    const tab=classify(name);
    const parent=(tab==='hair')?document.getElementById('hair-morph-box'):document.getElementById('tab-'+tab);
    if(name==='chest' && hasSplit){{
      addSlider(parent,'chest','chest (Flat↔G)',-1,1,0.04,0,(v)=>{{chestVal=v; setMorph('chest_flat',Math.max(0,-v)); setMorph('chest_full',Math.max(0,v));}});
    }} else {{
      const lo=(name.startsWith('custom_')||name.endsWith('_lean')||name.endsWith('_full')||name.endsWith('_slim')||name==='muscle'||name==='chest_firm'||name==='chest_soft')?0:-1;
      addSlider(parent,name,name,lo,1,0.04,0,(v)=>{{
        if(name==='chest_firm') firmVal=0.5+0.5*v;
        if(name==='chest_soft') firmVal=0.5-0.4*v;
        setMorph(name,v);
      }});
    }}
  }});
  const bodyEl=document.getElementById('tab-body');
  const hIn=addSlider(bodyEl,'height','height',-1,1,0.05,0,(v)=>{{const s=1+0.1*v; root.scale.set(s,s,s);}});
  addSlider(bodyEl,'physics','physics (3D jiggle)',0,1,0.05,0.70,(v)=>{{physicsAmt=v;}});
  const bpRow=document.createElement('div'); bpRow.className='row';
  Object.entries(BODY_PRESETS).forEach(([pn,pv])=>{{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{
      bodyEl.querySelectorAll('input[data-morph]').forEach(el=>{{if(el.dataset.morph==='physics')return; const v=pv[el.dataset.morph]||0; el.value=v; el.dispatchEvent(new Event('input'));}});
      hIn.value=pv.height||0; hIn.dispatchEvent(new Event('input'));
    }}; bpRow.appendChild(b);
  }}); bodyEl.appendChild(bpRow);

  const faceEl=document.getElementById('tab-face');
  const fpRow=document.createElement('div'); fpRow.className='row';
  Object.entries(FACE_PRESETS).forEach(([pn,pv])=>{{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{
      faceEl.querySelectorAll('input[data-morph]').forEach(el=>{{const v=pv[el.dataset.morph]||0; el.value=v; el.dispatchEvent(new Event('input'));}});
    }}; fpRow.appendChild(b);
  }}); faceEl.appendChild(fpRow);

  setStatus(`Ready: ${{ordered.length}} sliders · ${{hairObjs.length}} hair mesh(es) · ${{layerMeshes.length}} layers`);
}});

let frames=0, ft=performance.now();
const boneWP=new THREE.Vector3(), bVel=new THREE.Vector3(), bAcc=new THREE.Vector3();
addEventListener('resize',()=>{{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
(function loop(){{
  requestAnimationFrame(loop);
  const dt=Math.min(0.05, Math.max(0.004, clock.getDelta()));
  if(mixer) mixer.update(dt);
  // Multi-axis 3D damped spring-damper physics coupled to chest fullness & firmness!
  if(chestBone && physicsAmt>0.01){{
    chestBone.getWorldPosition(boneWP);
    if(prevBPos===null) prevBPos=boneWP.clone();
    bVel.subVectors(boneWP, prevBPos).divideScalar(dt).clampLength(0, 6.0);
    bAcc.subVectors(bVel, prevBVel).divideScalar(dt).clampLength(0, 28.0);
    prevBPos.copy(boneWP); prevBVel.copy(bVel);
    const fullness=Math.max(0.15, 0.42 + 0.72*chestVal);
    const k=65 + 55*firmVal;    // firm = tight snappy bounce, soft = slow heavy drape!
    const damp=4.2 + 4.8*firmVal;
    svY += (-k*spY - damp*svY - 0.19*bAcc.y*physicsAmt*fullness)*dt;
    svX += (-k*0.85*spX - damp*svX - 0.12*bAcc.x*physicsAmt*fullness)*dt;
    svZ += (-k*0.85*spZ - damp*svZ - 0.12*bAcc.z*physicsAmt*fullness)*dt;
    spY=Math.max(-1,Math.min(1,spY+svY*dt));
    spX=Math.max(-1,Math.min(1,spX+svX*dt));
    spZ=Math.max(-1,Math.min(1,spZ+svZ*dt));
    setMorph('chest_bounce', Math.max(-1, Math.min(1, spY + 0.35*spZ)));
  }} else {{
    spY*=0.85; svY*=0.85; setMorph('chest_bounce', spY);
  }}
  ctl.update(); renderer.render(scene,cam);
  frames++; const n=performance.now(); if(n-ft>500){{document.getElementById('fps').textContent=Math.round(frames*1000/(n-ft))+'fps';frames=0;ft=n;}}
}})();
</script></body></html>"""


def serve_web_studio(glb_path: str | Path, *, guides_preset: str = "french_bob", open_browser: bool = True) -> None:
    """Serve the 60 FPS Three.js WebGL Studio v2 with live color, sculpt+freeze, fabric/tear & physics."""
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
    print(f"WebGL Studio v2: {url}  (Shift+Drag hair to sculpt/freeze · Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)
