"""Interactive Three.js **WebGL World Studio** (`gintools/web_world_studio.py`).

Companion to `gintools/web_studio.py` (our Character Studio) — dedicated to **worlds, levels,
and full composed scenes**! Launches a lightweight local HTTP server with:
  - **44-Asset Catalog Browser** (Buildings, Nature, Creatures, Props — click to spawn & ground!)
  - **Unified Metric Auto-Scale** (`1 unit = 1.0 m`, human = `1.70 m`)
  - **Transform Gizmo** (Move / Rotate / Scale any spawned prop, building, or actor)
  - **Live GLSL Shader Switcher** (`Default PBR`, `Pixel`, `Cel`, `CRT`, `Wave`, **`Echo` 3D vibration-only!**)
  - **Atmosphere Mood Presets** (`Day Island`, `Golden Hour`, `Midnight`, `Cyber Neon`, `Volcanic`)
  - **Play Hero (`WASD`)** mode + **`G` Sonar Echo Pulse**
  - **Live In-House Engine Check** (runs `world_inspect.py --mode qa` and displays the sheet in-place!)
  - **Export GLB** (writes the entire modified world via `GLTFExporter`)

Usage:
    python3 -m gintools.web_world_studio /tmp/v95_showcase_world.glb [--no-browser] [--port 0]
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.parse
import webbrowser
from typing import Any

from gintools.world_packs import DEFAULT_WORLD_PACKS_ROOT, REAL_HEIGHT_M

_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Prometheus WebGL World Studio</title>
<style>
  :root { color-scheme: dark; --bg:#0b111a; --panel:#111927ee; --line:#243247; --acc:#38bdf8; --acc2:#a78bfa; --txt:#e2e8f0; --mut:#94a3b8; }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  html, body { margin:0; height:100%; overflow:hidden; background:var(--bg); color:var(--txt); }
  #app { display:grid; grid-template-columns:280px 1fr 270px; grid-template-rows:46px 1fr; height:100vh; }
  header { grid-column:1 / 4; display:flex; align-items:center; gap:8px; padding:0 12px; background:#0d1522; border-bottom:1px solid var(--line); }
  header h1 { font-size:14px; font-weight:700; margin:0 8px 0 0; color:#7dd3fc; letter-spacing:.03em; }
  button, select { background:#182436; color:var(--txt); border:1px solid #2b3c55; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--acc); background:#1f3048; }
  button.active { background:#0284c7; border-color:#38bdf8; color:#fff; }
  .spacer { flex:1; }
  aside { background:var(--panel); border-right:1px solid var(--line); overflow-y:auto; padding:10px; display:flex; flex-direction:column; gap:10px; }
  aside.right { border-right:none; border-left:1px solid var(--line); }
  h2 { font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--mut); margin:4px 0 2px; }
  #viewport { position:relative; overflow:hidden; }
  canvas { display:block; width:100%; height:100%; }
  #hud { position:absolute; left:12px; bottom:12px; font-size:11px; color:#cbd5e1; background:#0b111acc; padding:6px 10px; border-radius:6px; border:1px solid #243247; pointer-events:none; }
  .asset-row { display:flex; align-items:center; justify-content:space-between; gap:6px; padding:5px 7px; border-radius:6px; border:1px solid #1e2d42; background:#141f30; font-size:12px; cursor:pointer; }
  .asset-row:hover { border-color:var(--acc); background:#1a2b42; }
  .asset-row small { color:var(--mut); font-size:10px; }
  .row { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
  .qa-modal { position:fixed; inset:40px; background:#0d1522f2; border:1px solid #38bdf8; border-radius:10px; display:none; flex-direction:column; padding:12px; z-index:40; }
  .qa-modal.open { display:flex; }
  .qa-modal img { max-width:100%; max-height:calc(100% - 44px); object-fit:contain; margin:auto; border-radius:6px; }
  label { font-size:11px; color:var(--mut); display:flex; justify-content:space-between; }
  input[type=range] { width:100%; }
</style>
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
}}
</script>
</head>
<body>
<div id="app">
  <header>
    <h1>WORLD STUDIO</h1>
    <button id="btn-play" title="Toggle Hero WASD (P)">Play Hero [P]</button>
    <button id="btn-ping" title="Sonar Echo Pulse (G)">Echo Ping [G]</button>
    <select id="sel-shader" title="Live Post-Process Shader">
      <option value="default">Shader: Default PBR</option>
      <option value="echo">Shader: Echo (Vibrations)</option>
      <option value="wave">Shader: Sound Wave</option>
      <option value="cel">Shader: Cel / Toon</option>
      <option value="pixel">Shader: Pixel Art</option>
      <option value="crt">Shader: Retro CRT</option>
      <option value="cyber">Shader: Cyber Neon</option>
      <option value="noir">Shader: Film Noir</option>
    </select>
    <select id="sel-mood" title="Atmosphere Mood">
      <option value="day">Mood: Day Island</option>
      <option value="sunset">Mood: Golden Hour</option>
      <option value="night">Mood: Midnight</option>
      <option value="cyber">Mood: Cyber Neon</option>
    </select>
    <span class="spacer"></span>
    <button id="btn-qa">Engine Check</button>
    <button id="btn-export">Export GLB</button>
  </header>

  <aside>
    <h2>44-Asset Metric Catalog</h2>
    <div class="row">
      <select id="sel-cat" style="flex:1">
        <option value="">All Categories</option>
        <option value="building">Buildings</option>
        <option value="nature">Nature</option>
        <option value="creature">Creatures</option>
        <option value="prop">Props</option>
      </select>
    </div>
    <input id="q-cat" placeholder="Search wolf, castle, barrel..." style="padding:5px 8px;border-radius:6px;border:1px solid #2b3c55;background:#0e1726;color:#e2e8f0;font-size:12px"/>
    <div id="catalog-list" style="display:flex;flex-direction:column;gap:5px"></div>
  </aside>

  <div id="viewport">
    <div id="hud">Click asset to spawn · Click object to select · <b>G</b> Echo Ping · <b>P</b> Play Hero (WASD) · <b>W/E/R</b> Gizmo Move/Rot/Scale</div>
  </div>

  <aside class="right">
    <h2>Terrain Sculpt Brush</h2>
    <div class="row">
      <button data-sc="off" class="active">Select</button>
      <button data-sc="raise">Raise</button>
      <button data-sc="lower">Lower</button>
      <button data-sc="flatten">Flat</button>
      <button data-sc="smooth">Smooth</button>
    </div>
    <label><span>Brush Radius</span><span id="lbl-rad">5.5m</span></label>
    <input id="rng-rad" type="range" min="1.5" max="16.0" step="0.5" value="5.5"/>
    <label><span>Brush Strength</span><span id="lbl-str">0.35</span></label>
    <input id="rng-str" type="range" min="0.05" max="1.2" step="0.05" value="0.35"/>
    <h2>Transform Gizmo</h2>
    <div class="row">
      <button data-g="translate">Move [W]</button>
      <button data-g="rotate">Rot [E]</button>
      <button data-g="scale">Scale [R]</button>
      <button data-g="off">Off</button>
    </div>
    <div id="sel-info" style="font-size:11px;color:#94a3b8;padding:4px 0">Selected: none</div>
    <button id="btn-ground">Ground Selected</button>
    <button id="btn-del" style="border-color:#7f1d1d;color:#fca5a5">Delete Selected</button>
    <h2>Shader Intensity</h2>
    <label><span>Strength</span><span id="lbl-int">1.0</span></label>
    <input id="rng-int" type="range" min="0.2" max="2.0" step="0.05" value="1.0"/>
    <h2>Scene Info</h2>
    <div id="scene-info" style="font-size:11px;color:#cbd5e1;line-height:1.5">Loading scene...</div>
  </aside>
</div>

<div class="qa-modal" id="qa-modal">
  <div class="row" style="margin-bottom:8px">
    <strong style="color:#7dd3fc">In-House GPU EGL World QA Sheet</strong>
    <span class="spacer"></span>
    <span id="qa-meta" style="font-size:12px;color:#94a3b8"></span>
    <button id="btn-qa-close">Close</button>
  </div>
  <img id="qa-img" alt="QA sheet"/>
</div>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

const vp = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ antialias:true, preserveDrawingBuffer:true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(vp.clientWidth, vp.clientHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
vp.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2e4e72);
scene.fog = new THREE.FogExp2(0x4c78a4, 0.0085);

const camera = new THREE.PerspectiveCamera(45, vp.clientWidth / Math.max(1, vp.clientHeight), 0.1, 400);
camera.position.set(14, 16, 22);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
const tc = new TransformControls(camera, renderer.domElement);
tc.addEventListener('dragging-changed', e => orbit.enabled = !e.value);
scene.add(tc.getHelper());

const hemi = new THREE.HemisphereLight(0xdbeafe, 0x334155, 1.0);
const sun = new THREE.DirectionalLight(0xfff1d6, 2.2);
sun.position.set(22, 34, 18);
scene.add(hemi, sun);

const loader = new GLTFLoader();
const mixers = [];
const spawnables = [];
let heroObj = null;
let terrainObj = null;
let pulseOrigin = new THREE.Vector3(0, 8.5, 0);
let pulseAge = 0.0;
let playMode = false;
const keys = {};

// Post-process Depth + Color Composer supporting Echo / Wave / Pixel / Cel / CRT / Noir!
const renderTarget = new THREE.WebGLRenderTarget(vp.clientWidth, vp.clientHeight, { depthTexture: new THREE.DepthTexture() });
const composer = new EffectComposer(renderer, renderTarget);
composer.addPass(new RenderPass(scene, camera));

const PostShader = {
  uniforms: {
    tDiffuse: { value: null }, tDepth: { value: renderTarget.depthTexture },
    uMode: { value: 0 }, uTime: { value: 0 }, uIntensity: { value: 1.0 },
    uRes: { value: new THREE.Vector2(vp.clientWidth, vp.clientHeight) },
    uPulseOrigin: { value: pulseOrigin }, uPulseAge: { value: 0 },
    uInvVP: { value: new THREE.Matrix4() }, uNear: { value: 0.1 }, uFar: { value: 400.0 },
  },
  vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse, tDepth;
    uniform int uMode; uniform float uTime, uIntensity, uPulseAge, uNear, uFar;
    uniform vec2 uRes; uniform vec3 uPulseOrigin; uniform mat4 uInvVP;
    varying vec2 vUv;
    float luma(vec3 c){ return dot(c, vec3(0.299,0.587,0.114)); }
    float linD(float d){ float z=d*2.0-1.0; return (2.0*uNear*uFar)/max(1e-4, uFar+uNear-z*(uFar-uNear)); }
    vec3 wpos(vec2 uv, float d){ vec4 p=uInvVP*vec4(uv*2.0-1.0, d*2.0-1.0, 1.0); return p.xyz/max(1e-5,p.w); }
    void main(){
      if(uMode==0){ gl_FragColor=texture2D(tDiffuse,vUv); return; }
      if(uMode==1){ // ECHO (3D depth-buffer vibrations!)
        float d=texture2D(tDepth,vUv).r;
        if(d>=0.9992){ gl_FragColor=vec4(0.0,0.002,0.008,1.0); return; }
        vec3 wp=wpos(vUv,d); float dist=length(wp-uPulseOrigin); float ld=linD(d);
        vec2 t=1.2/max(vec2(1.0),uRes);
        float de=(abs(linD(texture2D(tDepth,vUv+vec2(t.x,0.0)).r)-ld)+abs(linD(texture2D(tDepth,vUv-vec2(t.x,0.0)).r)-ld)+abs(linD(texture2D(tDepth,vUv+vec2(0.0,t.y)).r)-ld))/max(0.4,ld);
        float edge=clamp(smoothstep(0.025,0.14,de)*1.2+smoothstep(0.05,0.2,abs(luma(texture2D(tDiffuse,vUv+vec2(t.x,0.0)).rgb)-luma(texture2D(tDiffuse,vUv).rgb)))*0.7,0.0,1.0);
        float rm=mod(uPulseAge*12.0,38.0);
        float fm=exp(-pow((dist-rm)/1.1,2.0));
        float wm=(dist<rm)?exp(-(rm-dist)/7.5)*0.85:0.0;
        float r2=mod((uPulseAge+1.4)*12.0,38.0);
        float f2=exp(-pow((dist-r2)/1.4,2.0))*0.6;
        vec3 col=vec3(0.03,0.13,0.24)*(fm+wm+f2)*(0.6+0.4*sin(dist*6.0-uTime*8.0))
                +vec3(0.14,0.9,1.0)*edge*(wm*1.3+fm*2.0)
                +vec3(0.45,0.5,1.0)*edge*f2
                +vec3(0.9,0.99,1.0)*fm*(0.5+0.9*edge);
        gl_FragColor=vec4(clamp(col*uIntensity,0.0,1.0),1.0); return;
      }
      if(uMode==2){ // WAVE
        vec2 c=vUv-0.5; float d=length(c); float rip=sin(d*30.0-uTime*6.0)*exp(-d*1.8);
        vec3 col=texture2D(tDiffuse,vUv+normalize(c+1e-4)*rip*0.008*uIntensity).rgb*vec3(0.65,0.92,1.1);
        float ring=pow(max(0.0,sin(d*24.0-uTime*5.0)),12.0);
        float wy=0.1+0.04*sin(vUv.x*28.0-uTime*7.0);
        float rib=exp(-abs(vUv.y-wy)*120.0);
        gl_FragColor=vec4(clamp(col+vec3(0.18,0.92,1.0)*ring+vec3(1.0,0.3,0.8)*rib,0.0,1.0),1.0); return;
      }
      if(uMode==3){ // CEL
        vec2 t=1.2/max(vec2(1.0),uRes); float l0=luma(texture2D(tDiffuse,vUv).rgb);
        float e=abs(l0-luma(texture2D(tDiffuse,vUv+vec2(t.x,0.0)).rgb))+abs(l0-luma(texture2D(tDiffuse,vUv+vec2(0.0,t.y)).rgb));
        vec3 c=texture2D(tDiffuse,vUv).rgb; float b=(l0<0.25)?0.22:(l0<0.55?0.52:(l0<0.8?0.78:0.98));
        gl_FragColor=vec4(mix(c*(b/max(0.05,l0)),vec3(0.06,0.07,0.12),smoothstep(0.09,0.2,e*uIntensity)),1.0); return;
      }
      if(uMode==4){ // PIXEL
        float px=max(2.0,round(3.0*uIntensity)); vec2 g=max(vec2(16.0),uRes/px);
        vec3 c=texture2D(tDiffuse,(floor(vUv*g)+0.5)/g).rgb;
        gl_FragColor=vec4(floor(c*10.0+0.5)/10.0,1.0); return;
      }
      if(uMode==5){ // CRT
        vec3 c=texture2D(tDiffuse,vUv).rgb*(0.85+0.15*sin(vUv.y*uRes.y*1.8));
        float v=1.0-0.38*dot(vUv-0.5,vUv-0.5)*2.2;
        gl_FragColor=vec4(clamp(c*v*1.1,0.0,1.0),1.0); return;
      }
      if(uMode==7){ // CYBER
        vec2 t=1.2/max(vec2(1.0),uRes); float l0=luma(texture2D(tDiffuse,vUv).rgb);
        float e=smoothstep(0.04,0.2,abs(l0-luma(texture2D(tDiffuse,vUv+vec2(t.x,0.0)).rgb))+abs(l0-luma(texture2D(tDiffuse,vUv+vec2(0.0,t.y)).rgb)));
        float beam=exp(-pow((fract(vUv.y-uTime*0.22)-0.5)*10.0,2.0));
        vec3 neon=mix(vec3(0.0,0.95,1.0),vec3(1.0,0.14,0.72),vUv.y)*e*(1.3+0.5*beam);
        gl_FragColor=vec4(clamp(texture2D(tDiffuse,vUv).rgb*0.25+neon+vec3(0.04,0.2,0.26)*beam,0.0,1.0),1.0); return;
      }
      // NOIR
      vec3 c=texture2D(tDiffuse,vUv).rgb; float l=smoothstep(0.1,0.9,luma(c));
      float rd=clamp((c.r-max(c.g,c.b))*3.8,0.0,1.0);
      gl_FragColor=vec4(mix(vec3(l),vec3(c.r*1.2,c.g*0.25,c.b*0.25),rd*0.85),1.0);
    }`
};
const pass = new ShaderPass(PostShader);
composer.addPass(pass);

const SHADER_MAP = { default:0, echo:1, wave:2, cel:3, pixel:4, crt:5, noir:6, cyber:7 };
document.getElementById('sel-shader').onchange = e => { pass.uniforms.uMode.value = SHADER_MAP[e.target.value] ?? 0; pulseAge = 0; };
document.getElementById('rng-int').oninput = e => { pass.uniforms.uIntensity.value = +e.target.value; document.getElementById('lbl-int').textContent = e.target.value; };
document.getElementById('btn-ping').onclick = () => { pulseAge = 0; };
document.getElementById('btn-play').onclick = () => { playMode = !playMode; document.getElementById('btn-play').classList.toggle('active', playMode); };

const MOODS = {
  day:    [0x2e4e72, 0x4c78a4, 0xfff1d6, 2.2, 0.006],
  sunset: [0x6b3a4f, 0xd47a52, 0xffb36b, 2.6, 0.009],
  night:  [0x080f1e, 0x0b162a, 0x9ec5fe, 1.1, 0.012],
  cyber:  [0x09051a, 0x170c30, 0x38bdf8, 1.9, 0.014],
};
document.getElementById('sel-mood').onchange = e => {
  const [bg, fog, sc, si, fd] = MOODS[e.target.value] || MOODS.day;
  scene.background = new THREE.Color(bg);
  scene.fog = new THREE.FogExp2(fog, fd);
  sun.color.setHex(sc); sun.intensity = si;
};

function groundObj(obj) {
  if (!terrainObj) return;
  const box = new THREE.Box3().setFromObject(obj);
  const ctr = box.getCenter(new THREE.Vector3());
  const rc = new THREE.Raycaster(new THREE.Vector3(ctr.x, box.max.y + 80, ctr.z), new THREE.Vector3(0, -1, 0));
  const hits = rc.intersectObject(terrainObj, true);
  if (hits.length) obj.position.y += (hits[0].point.y - box.min.y);
}

loader.load('/scene.glb', g => {
  scene.add(g.scene);
  g.scene.traverse(o => {
    if (o.name === 'Terrain') terrainObj = o;
    if (o.name.startsWith('Actor_')) {
      spawnables.push(o);
      if (/hero|player/i.test(o.name)) heroObj = o;
    }
  });
  if (g.animations.length) {
    const mx = new THREE.AnimationMixer(g.scene);
    const clip = g.animations.find(a => /walk/i.test(a.name)) || g.animations[0];
    mx.clipAction(clip).play();
    mixers.push(mx);
  }
  const tgt = heroObj ? heroObj.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(0, 8, 0);
  pulseOrigin.copy(tgt);
  orbit.target.copy(tgt).add(new THREE.Vector3(0, 1.2, 0));
  camera.position.copy(orbit.target).add(new THREE.Vector3(7, 5, 11));
  document.getElementById('scene-info').textContent = `Loaded scene · ${spawnables.length} actors · ${g.animations.length} clips`;
});

// Live Terrain Sculpting Brush state (`off|raise|lower|flatten|smooth`)
let sculptMode = 'off';
let sculptRadius = 5.5;
let sculptStrength = 0.35;
let isSculpting = false;
let flattenY = null;
document.querySelectorAll('[data-sc]').forEach(b => b.onclick = () => {
  sculptMode = b.dataset.sc;
  document.querySelectorAll('[data-sc]').forEach(x => x.classList.toggle('active', x === b));
  if (sculptMode !== 'off') tc.detach();
});
document.getElementById('rng-rad').oninput = e => { sculptRadius = +e.target.value; document.getElementById('lbl-rad').textContent = e.target.value + 'm'; };
document.getElementById('rng-str').oninput = e => { sculptStrength = +e.target.value; document.getElementById('lbl-str').textContent = e.target.value; };

function applySculptAt(hitPoint, mode) {
  if (!terrainObj || mode === 'off') return;
  terrainObj.traverse(m => {
    if (!m.isMesh || !m.geometry?.attributes?.position) return;
    const pos = m.geometry.attributes.position;
    const lp = m.worldToLocal(hitPoint.clone());
    let avg = 0, cnt = 0;
    if (mode === 'smooth') {
      for (let i = 0; i < pos.count; i++) {
        const d = Math.hypot(pos.getX(i) - lp.x, pos.getZ(i) - lp.z);
        if (d < sculptRadius) { avg += pos.getY(i); cnt++; }
      }
      avg = cnt ? (avg / cnt) : lp.y;
    }
    if (mode === 'flatten' && flattenY === null) flattenY = lp.y;
    let changed = false;
    for (let i = 0; i < pos.count; i++) {
      const d = Math.hypot(pos.getX(i) - lp.x, pos.getZ(i) - lp.z);
      if (d >= sculptRadius) continue;
      const w = Math.pow(1.0 - d / sculptRadius, 1.6) * sculptStrength;
      let y = pos.getY(i);
      if (mode === 'raise') y += w * 0.45;
      else if (mode === 'lower') y -= w * 0.45;
      else if (mode === 'flatten') y += (flattenY - y) * Math.min(1, w * 0.65);
      else if (mode === 'smooth') y += (avg - y) * Math.min(1, w * 0.65);
      pos.setY(i, y);
      changed = true;
    }
    if (changed) {
      pos.needsUpdate = true;
      m.geometry.computeVertexNormals();
      for (const sp of spawnables) {
        const wp = sp.getWorldPosition(new THREE.Vector3());
        if (Math.hypot(wp.x - hitPoint.x, wp.z - hitPoint.z) < sculptRadius + 2.0) groundObj(sp);
      }
    }
  });
}

// Raycast select, sculpt brush & click-to-ping
const ray = new THREE.Raycaster();
function raycastPointer(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
}
renderer.domElement.addEventListener('pointerdown', e => {
  if (tc.dragging) return;
  raycastPointer(e);
  if (sculptMode !== 'off' && terrainObj && e.button === 0) {
    const th = ray.intersectObject(terrainObj, true);
    if (th.length) { isSculpting = true; orbit.enabled = false; flattenY = null; applySculptAt(th[0].point, sculptMode); return; }
  }
  const hits = ray.intersectObjects(spawnables, true);
  if (hits.length) {
    let p = hits[0].object;
    while (p.parent && !spawnables.includes(p)) p = p.parent;
    tc.attach(p);
    document.getElementById('sel-info').textContent = `Selected: ${p.name}`;
  } else if (pass.uniforms.uMode.value === 1 && terrainObj) {
    const th = ray.intersectObject(terrainObj, true);
    if (th.length) { pulseOrigin.copy(th[0].point); pulseAge = 0; }
  }
});
renderer.domElement.addEventListener('pointermove', e => {
  if (!isSculpting || !terrainObj) return;
  raycastPointer(e);
  const th = ray.intersectObject(terrainObj, true);
  if (th.length) applySculptAt(th[0].point, sculptMode);
});
window.addEventListener('pointerup', () => { if (isSculpting) { isSculpting = false; orbit.enabled = true; flattenY = null; } });

document.querySelectorAll('[data-g]').forEach(b => b.onclick = () => {
  if (b.dataset.g === 'off') tc.detach(); else tc.setMode(b.dataset.g);
});
document.getElementById('btn-ground').onclick = () => { if (tc.object) groundObj(tc.object); };
document.getElementById('btn-del').onclick = () => {
  if (!tc.object) return;
  const o = tc.object; tc.detach(); scene.remove(o);
  const i = spawnables.indexOf(o); if (i >= 0) spawnables.splice(i, 1);
};
document.getElementById('btn-qa').onclick = async () => {
  document.getElementById('qa-modal').classList.add('open');
  document.getElementById('qa-meta').textContent = 'Running GPU EGL audit...';
  const res = await fetch('/api/qa'); const d = await res.json();
  document.getElementById('qa-img').src = '/qa.jpg?t=' + Date.now();
  document.getElementById('qa-meta').textContent = `${d.backend} · ${d.elapsed_ms}ms · walk=${d.audit?.walkable_pct}%`;
};
document.getElementById('btn-qa-close').onclick = () => document.getElementById('qa-modal').classList.remove('open');
document.getElementById('btn-export').onclick = () => {
  const exp = new GLTFExporter();
  exp.parse(scene, buf => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([buf], { type:'model/gltf-binary' }));
    a.download = 'prometheus_world.glb'; a.click();
  }, err => console.error(err), { binary:true });
};

window.addEventListener('keydown', e => {
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  keys[k] = true;
  if (k === 'g') pulseAge = 0;
  if (k === 'p') document.getElementById('btn-play').click();
  if (k === 'x') {
    const sel = document.getElementById('sel-shader');
    sel.selectedIndex = (sel.selectedIndex + 1) % sel.options.length;
    sel.onchange({ target: sel });
  }
  if (!playMode) {
    if (k === 'w') tc.setMode('translate');
    else if (k === 'e') tc.setMode('rotate');
    else if (k === 'r') tc.setMode('scale');
  }
});
window.addEventListener('keyup', e => keys[e.key.toLowerCase()] = false);

// Load 44-asset catalog with real-world metric heights
let catalog = [];
async function loadCatalog() {
  const res = await fetch('/api/catalog');
  catalog = (await res.json()).assets || [];
  renderCatalog();
}
function renderCatalog() {
  const q = document.getElementById('q-cat').value.toLowerCase();
  const c = document.getElementById('sel-cat').value;
  const box = document.getElementById('catalog-list'); box.innerHTML = '';
  for (const a of catalog) {
    if (c && a.category !== c) continue;
    if (q && !a.name.toLowerCase().includes(q) && !(a.tags||[]).join(' ').includes(q)) continue;
    const row = document.createElement('div'); row.className = 'asset-row';
    row.innerHTML = `<span>${a.name.replace(/_/g,' ')}</span><small>${a.target_h_m ? a.target_h_m+'m' : a.category}</small>`;
    row.onclick = () => {
      loader.load(`/api/asset?id=${encodeURIComponent(a.id)}`, g => {
        const obj = g.scene; obj.name = `Spawn_${a.name}`;
        const box3 = new THREE.Box3().setFromObject(obj);
        const h = Math.max(0.01, box3.max.y - box3.min.y);
        if (a.target_h_m) obj.scale.setScalar(a.target_h_m / h);
        obj.position.copy(orbit.target);
        scene.add(obj); groundObj(obj); spawnables.push(obj); tc.attach(obj);
      });
    };
    box.appendChild(row);
  }
}
document.getElementById('q-cat').oninput = renderCatalog;
document.getElementById('sel-cat').onchange = renderCatalog;
loadCatalog();

const clock = new THREE.Clock();
function tick() {
  requestAnimationFrame(tick);
  const dt = Math.min(0.05, clock.getDelta());
  pulseAge += dt;
  mixers.forEach(m => m.update(dt));
  if (playMode && heroObj) {
    const spd = (keys['shift'] ? 7.0 : 3.5) * dt;
    let moved = false;
    if (keys['w']) { heroObj.translateZ(spd); moved = true; }
    if (keys['s']) { heroObj.translateZ(-spd); moved = true; }
    if (keys['a']) heroObj.rotation.y += 2.2 * dt;
    if (keys['d']) heroObj.rotation.y -= 2.2 * dt;
    if (moved) { groundObj(heroObj); pulseOrigin.copy(heroObj.getWorldPosition(new THREE.Vector3())); if (pulseAge > 0.35) pulseAge = 0; }
    orbit.target.lerp(heroObj.getWorldPosition(new THREE.Vector3()).add(new THREE.Vector3(0,1.2,0)), 0.14);
  }
  orbit.update();
  camera.updateMatrixWorld();
  const invVP = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).invert();
  pass.uniforms.uTime.value = clock.elapsedTime;
  pass.uniforms.uPulseAge.value = pulseAge;
  pass.uniforms.uInvVP.value.copy(invVP);
  pass.uniforms.uNear.value = camera.near;
  pass.uniforms.uFar.value = camera.far;
  composer.render();
}
tick();
window.addEventListener('resize', () => {
  const w = vp.clientWidth, h = Math.max(1, vp.clientHeight);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  renderer.setSize(w, h); composer.setSize(w, h);
  pass.uniforms.uRes.value.set(w, h);
});
</script>
</body>
</html>
"""


def build_catalog_payload(root: Path | None = None) -> dict[str, Any]:
    """Return catalog assets enriched with unified real-world metric target heights."""
    base = root if root is not None else DEFAULT_WORLD_PACKS_ROOT
    cat_p = base / "catalog.json"
    if not cat_p.is_file():
        return {"assets": []}
    data = json.loads(cat_p.read_text(encoding="utf-8"))
    sorted_heights = sorted(REAL_HEIGHT_M.items(), key=lambda kv: -len(kv[0]))
    for a in data.get("assets") or []:
        sl = str(a.get("name", "")).lower().replace("_blue", "").replace("building_", "")
        sl_base = sl.replace("_lod", "")
        for k, hm in sorted_heights:
            if k == sl or k == sl_base or k in sl:
                a["target_h_m"] = hm
                break
    return data


def create_world_studio_server(glb_path: str | Path, *, port: int = 0) -> ThreadingHTTPServer:
    """Create the local HTTP server serving WebGL World Studio for `glb_path`."""
    src_p = Path(glb_path).expanduser().resolve()
    qa_out = Path("/tmp/web_world_studio_qa.jpg")
    cat_data = build_catalog_payload()
    by_id = {a["id"]: Path(a["path"]) for a in cat_data.get("assets") or [] if a.get("path")}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, _HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/scene.glb" and src_p.is_file():
                self._send(200, src_p.read_bytes(), "model/gltf-binary")
            elif parsed.path == "/api/catalog":
                self._send(200, json.dumps(cat_data).encode("utf-8"), "application/json")
            elif parsed.path == "/api/asset":
                qs = urllib.parse.parse_qs(parsed.query)
                aid = (qs.get("id") or [""])[0]
                ap = by_id.get(aid)
                if ap is not None and ap.is_file():
                    self._send(200, ap.read_bytes(), "model/gltf-binary")
                else:
                    self._send(404, b"asset not found", "text/plain")
            elif parsed.path == "/api/qa":
                from gintools.world_inspect import inspect_world_glb

                rep = inspect_world_glb(src_p, qa_out, mode="qa")
                self._send(200, json.dumps(rep).encode("utf-8"), "application/json")
            elif parsed.path == "/qa.jpg" and qa_out.is_file():
                self._send(200, qa_out.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

    return ThreadingHTTPServer(("127.0.0.1", int(port)), _Handler)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch Prometheus WebGL World Studio (Three.js + live shaders + 44-asset catalog).")
    ap.add_argument("glb", help="Path to world or composed scene .glb")
    ap.add_argument("--port", type=int, default=0, help="Local port (default: auto)")
    ap.add_argument("--no-browser", action="store_true", help="Print URL without opening browser")
    args = ap.parse_args(argv)
    srv = create_world_studio_server(args.glb, port=args.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"[world_studio] serving {args.glb} at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
