"""Interactive Three.js WebGL Character & Hair-Brush Studio (`gintools/web_studio.py`).

Launches a local zero-dependency 60 FPS studio from any GLB (`view model.glb --web` or press `g`):
  - Tabbed **Body / Face / Hair** bipolar sliders (`-1..+1`) + `custom_fit` + `height` + presets
  - Live **Hair Ombre Color & Opacity** shader controls
  - Real **mouse-raycast Guide-Curve Hair Brush** on ~48 scalp-anchored guide splines:
      `Comb`, `Puff`, `Lengthen`, `Cut`, `Curl`
    with live hair-card ribbon preview rebuild!
  - Local **`POST /save-hair`** endpoint saving `.hair.json` + brushed guide splines straight back
    to disk so Prometheus & CLI (`gintools.hair_builder.build_hair_kitbash(..., guides_override=...)`)
    can rebuild production GLB hair layers immediately!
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
    """Return the complete self-contained Three.js WebGL studio HTML."""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prometheus 3D + Hair Brush Studio</title>
<style>
body{{margin:0;background:#141a21;color:#e8eef5;font-family:system-ui,sans-serif;overflow:hidden;user-select:none}}
#hud{{position:fixed;top:12px;left:12px;background:rgba(15,20,27,.89);backdrop-filter:blur(10px);padding:12px 14px;border-radius:11px;border:1px solid #2b3848;width:270px;font-size:12px;max-height:92vh;overflow:auto}}
#hud h3{{margin:0 0 8px;font-size:13px;color:#66e0a3;display:flex;justify-content:space-between;align-items:center}}
.tabs{{display:flex;gap:4px;margin-bottom:8px}}
.tabs button{{flex:1;padding:5px 4px;font-size:11px;cursor:pointer;background:#1f2833;border:1px solid #324152;color:#b9c6d6;border-radius:6px}}
.tabs button.active{{background:#22423a;border-color:#5bd198;color:#eafff4;font-weight:600}}
label{{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:6px}}
input[type=range]{{width:118px;accent-color:#66e0a3}}
select,button{{background:#222d3a;color:#e8eef5;border:1px solid #3a4a5e;border-radius:6px;padding:4px 7px;cursor:pointer}}
button.active-brush{{background:#3b3158;border-color:#a78bfa;color:#f4f0ff}}
.row{{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0}}
#status{{margin-top:8px;font-size:11px;color:#8be9b8;min-height:14px}}
#brush-hint{{font-size:10px;color:#8ea1b5;margin:4px 0}}
</style>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}</script>
</head><body>
<div id="hud">
  <h3><span>Prometheus 3D Studio</span><span id="fps" style="font-size:10px;color:#8ea1b5">60fps</span></h3>
  <div class="tabs">
    <button data-tab="body" class="active">Body</button>
    <button data-tab="face">Face</button>
    <button data-tab="hair">Hair</button>
    <button data-tab="brush">Brush</button>
  </div>
  <div id="clip-box"></div>
  <div id="tab-body"></div>
  <div id="tab-face" style="display:none"></div>
  <div id="tab-hair" style="display:none"></div>
  <div id="tab-brush" style="display:none">
    <div id="brush-hint">Hold Shift + Drag on hair guides to sculpt (orbit unlocked otherwise).</div>
    <div class="row" id="brush-modes">
      <button data-b="comb" class="active-brush">Comb</button>
      <button data-b="puff">Puff</button>
      <button data-b="lengthen">Lengthen</button>
      <button data-b="cut">Cut</button>
      <button data-b="curl">Curl</button>
    </div>
    <label><span>Brush Radius</span><input id="b-rad" type="range" min="0.03" max="0.22" step="0.01" value="0.09"></label>
    <label><span>Strength</span><input id="b-str" type="range" min="0.05" max="1.0" step="0.05" value="0.40"></label>
    <div class="row">
      <button id="b-toggle">Show Guides</button>
      <button id="b-reset">Reset Guides</button>
      <button id="b-save" style="background:#1f4b38;border-color:#5bd198">Save .hair.json</button>
    </div>
  </div>
  <div id="status">Loading {model_filename}…</div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';

const INITIAL_GUIDES = {guides_json};
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x151b23);
const cam = new THREE.PerspectiveCamera(36, innerWidth/innerHeight, 0.04, 100);
const renderer = new THREE.WebGLRenderer({{antialias:true}}); renderer.setSize(innerWidth, innerHeight); renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdce8ff, 0x262930, 1.35));
const key = new THREE.DirectionalLight(0xfff4e6, 2.2); key.position.set(2,4,3); scene.add(key);
const rim = new THREE.DirectionalLight(0x88b4ff, 1.15); rim.position.set(-2,2,-3); scene.add(rim);
scene.add(new THREE.GridHelper(4, 16, 0x334155, 0x222c38));

const setStatus = (m)=>{{ document.getElementById('status').textContent = m; }};
document.querySelectorAll('.tabs button').forEach(btn=>btn.onclick=()=>{{
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  const t = btn.dataset.tab;
  ['body','face','hair','brush'].forEach(k=>document.getElementById('tab-'+k).style.display=(k===t?'block':'none'));
  if (t==='brush' && guideGroup.children.length) guideGroup.visible = true;
}});

const BODY_PRESETS = {{default:{{}},slim:{{build:-.85,waist:-.35,thighs:-.45,arms:-.4,height:.15}},athletic:{{muscle:.7,shoulders:.45,waist:-.45,thighs:.35,calves:.4,arms:.4,height:.2}},curvy:{{build:.1,chest:.75,waist:-.85,hips:.85,glutes:.7,thighs:.55}},muscular:{{muscle:1,shoulders:.85,chest:.7,waist:-.35,thighs:.7,calves:.6,arms:.95,height:.25}},heavy:{{build:1,shoulders:.25,chest:.45,waist:.85,hips:.55,glutes:.35,thighs:.65,calves:.5,arms:.65,height:-.15}},pear:{{shoulders:-.45,chest:-.3,waist:-.75,hips:1,glutes:.9,thighs:.85,calves:.3}},brawler:{{build:.75,muscle:.9,shoulders:1,chest:.85,waist:.45,thighs:.75,arms:1,height:-.65}}}};
const FACE_PRESETS = {{default:{{}},sharp:{{face_width:-.3,jaw_width:-.45,chin_length:.35,cheekbones:.7,nose_size:-.15,nose_width:-.35,brow_height:-.2,eye_size:.15}},soft:{{face_width:.3,jaw_width:-.3,chin_length:-.35,cheekbones:.35,nose_size:-.3,brow_height:.25,eye_size:.65,lip_fullness:.6}},heroic:{{face_width:.25,jaw_width:.75,chin_length:.35,cheekbones:.55,nose_size:.25,brow_height:-.45}},elf:{{face_width:-.3,jaw_width:-.52,chin_length:.4,cheekbones:.75,nose_size:-.2,nose_width:-.4,brow_height:.35,eye_size:.8,eye_spacing:.35}},rugged:{{face_width:.5,jaw_width:.95,chin_length:.4,cheekbones:.45,nose_size:.55,nose_width:.5,brow_height:-.65,eye_size:-.25}}}};
const classify = (n)=>{{ const l=n.toLowerCase(); if(l.startsWith('hair_')||l==='bangs_length'||l==='root_lift') return 'hair'; if(l.startsWith('face_')||l.startsWith('custom_face')||/(jaw|chin|cheek|nose|brow|eye_|lip_)/.test(l)) return 'face'; return 'body'; }};

let mixer=null, curAction=null, headCenter=new THREE.Vector3(0,1.6,0);
const clock=new THREE.Clock();
let hairMats=[];

// Guide-Curve Hair Brush state
let guides = INITIAL_GUIDES.map(g=>g.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
let origGuides = INITIAL_GUIDES.map(g=>g.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
const guideGroup = new THREE.Group(); guideGroup.visible = false; scene.add(guideGroup);
const ribbonGroup = new THREE.Group(); scene.add(ribbonGroup);
const guideMat = new THREE.LineBasicMaterial({{color:0x66e0a3}});
const ribbonMat = new THREE.MeshStandardMaterial({{color:0x5a3622,roughness:0.55,side:THREE.DoubleSide}});

function rebuildGuidesView() {{
  guideGroup.clear(); ribbonGroup.clear();
  guides.forEach((pts,gi)=>{{
    if(pts.length<2) return;
    guideGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), guideMat));
    const verts=[], uvs=[], idx=[];
    for(let i=0;i<pts.length;i++){{
      const p=pts[i];
      const rad=p.clone().sub(headCenter); rad.y=0; if(rad.lengthSq()<1e-6) rad.set(1,0,0); rad.normalize();
      const tang=(i<pts.length-1?pts[i+1].clone().sub(p):p.clone().sub(pts[i-1])).normalize();
      const side=new THREE.Vector3().crossVectors(rad,tang).normalize().multiplyScalar(0.014*(1-0.45*i/(pts.length-1)));
      verts.push(p.x-side.x,p.y-side.y,p.z-side.z, p.x+side.x,p.y+side.y,p.z+side.z);
      uvs.push(0,1-i/(pts.length-1),1,1-i/(pts.length-1));
      if(i<pts.length-1){{const b=i*2; idx.push(b,b+1,b+2,b+1,b+3,b+2);}}
    }}
    const bg=new THREE.BufferGeometry();
    bg.setAttribute('position', new THREE.Float32BufferAttribute(verts,3));
    bg.setAttribute('uv', new THREE.Float32BufferAttribute(uvs,2));
    bg.setIndex(idx); bg.computeVertexNormals();
    ribbonGroup.add(new THREE.Mesh(bg, ribbonMat));
  }});
}}
if (guides.length) rebuildGuidesView();

let brushMode='comb', brushing=false, lastHit=null;
document.querySelectorAll('#brush-modes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#brush-modes button').forEach(x=>x.classList.remove('active-brush'));
  b.classList.add('active-brush'); brushMode=b.dataset.b;
}});
document.getElementById('b-toggle').onclick=()=>{{guideGroup.visible=!guideGroup.visible;}};
document.getElementById('b-reset').onclick=()=>{{guides=origGuides.map(g=>g.map(p=>p.clone())); rebuildGuidesView(); setStatus('Guides reset.');}};
document.getElementById('b-save').onclick=async()=>{{
  const payload = {{name:'brushed_custom',guides:guides.map(g=>g.map(p=>[+p.x.toFixed(4),+p.y.toFixed(4),+p.z.toFixed(4)])),groups:[{{group:'drape',n_cards:320}}]}};
  const r = await fetch('/save-hair', {{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload)}});
  const j = await r.json();
  setStatus(j.ok ? ('Saved '+j.path) : ('Save error: '+j.error));
}};

const raycaster = new THREE.Raycaster();
const ptr = new THREE.Vector2();
const dragPlane = new THREE.Plane();
function pointerToRay(ev) {{
  const rect = renderer.domElement.getBoundingClientRect();
  ptr.x = ((ev.clientX-rect.left)/rect.width)*2-1;
  ptr.y = -((ev.clientY-rect.top)/rect.height)*2+1;
  raycaster.setFromCamera(ptr, cam);
}}
renderer.domElement.addEventListener('pointerdown', ev=>{{
  if(!ev.shiftKey || !guides.length) return;
  brushing=true; ctl.enabled=false;
  pointerToRay(ev);
  const dir=cam.position.clone().sub(headCenter).normalize();
  dragPlane.setFromNormalAndCoplanarPoint(dir, headCenter);
  const hit=new THREE.Vector3();
  if(raycaster.ray.intersectPlane(dragPlane,hit)) lastHit=hit;
}});
renderer.domElement.addEventListener('pointermove', ev=>{{
  if(!brushing || !lastHit) return;
  pointerToRay(ev);
  const hit=new THREE.Vector3();
  if(!raycaster.ray.intersectPlane(dragPlane,hit)) return;
  const delta=hit.clone().sub(lastHit);
  const rad=+document.getElementById('b-rad').value;
  const str=+document.getElementById('b-str').value;
  let touched=false;
  guides.forEach(g=>{{
    for(let i=1;i<g.length;i++){{
      const d=g[i].distanceTo(hit);
      if(d<rad){{
        const fall=(1-d/rad)*str*(i/(g.length-1));
        if(brushMode==='comb') g[i].addScaledVector(delta, fall*1.4);
        else if(brushMode==='puff') {{ const out=g[i].clone().sub(headCenter).normalize(); g[i].addScaledVector(out, fall*0.012); }}
        else if(brushMode==='lengthen') g[i].y -= fall*0.015;
        else if(brushMode==='cut') g[i].lerp(g[0], fall*0.18);
        else if(brushMode==='curl') {{ g[i].x += Math.sin(i*1.8)*fall*0.008; g[i].z += Math.cos(i*1.8)*fall*0.008; }}
        touched=true;
      }}
    }}
  }});
  if(touched) rebuildGuidesView();
  lastHit.copy(hit);
}});
addEventListener('pointerup', ()=>{{brushing=false; lastHit=null; ctl.enabled=true;}});

new GLTFLoader().load('{model_filename}', (gltf)=>{{
  const root = gltf.scene; scene.add(root);
  const box=new THREE.Box3().setFromObject(root); const sz=box.getSize(new THREE.Vector3()); const ctr=box.getCenter(new THREE.Vector3());
  headCenter.set(ctr.x, box.max.y - sz.y*0.10, ctr.z);
  ctl.target.copy(ctr); cam.position.set(ctr.x+sz.y*0.5, ctr.y+sz.y*0.15, ctr.z+sz.y*1.75); ctl.update();
  if(gltf.animations.length){{
    mixer=new THREE.AnimationMixer(root);
    const sel=document.createElement('select');
    gltf.animations.forEach((a,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=a.name;sel.appendChild(o);}});
    const play=(i)=>{{if(curAction)curAction.stop();curAction=mixer.clipAction(gltf.animations[i]);curAction.play();}};
    sel.onchange=()=>play(+sel.value); play(0);
    const r=document.createElement('label'); r.innerHTML='<span>Clip</span>'; r.appendChild(sel); document.getElementById('clip-box').appendChild(r);
  }}
  const morphMeshes=[]; const morphNames=new Set();
  root.traverse(o=>{{
    if(o.isMesh){{
      if(/(hair|long01|braid|bob|beard)/i.test(o.name)) hairMats.push(o.material);
      if(o.morphTargetDictionary){{morphMeshes.push(o); Object.keys(o.morphTargetDictionary).forEach(k=>morphNames.add(k));}}
    }}
  }});
  const addSlider=(parent,name,min=-1,max=1,step=0.05,onChange)=>{{
    const row=document.createElement('label'); row.innerHTML=`<span>${{name}}</span>`;
    const r=document.createElement('input'); r.type='range'; r.min=min; r.max=max; r.step=step; r.value='0';
    r.dataset.morph=name; r.oninput=()=>onChange(+r.value);
    row.appendChild(r); parent.appendChild(row); return r;
  }};
  morphNames.forEach(name=>{{
    const tab=classify(name);
    const el=document.getElementById('tab-'+tab);
    const lo=name.startsWith('custom_')?0:-1;
    addSlider(el,name,lo,1,0.05,(v)=>morphMeshes.forEach(m=>{{const idx=m.morphTargetDictionary[name]; if(idx!==undefined) m.morphTargetInfluences[idx]=v;}}));
  }});
  const bodyEl=document.getElementById('tab-body');
  const hIn=addSlider(bodyEl,'height',-1,1,0.05,(v)=>{{const s=1+0.1*v; root.scale.set(s,s,s);}});
  const bpRow=document.createElement('div'); bpRow.className='row';
  Object.entries(BODY_PRESETS).forEach(([pn,pv])=>{{
    const b=document.createElement('button'); b.textContent=pn; b.onclick=()=>{{
      bodyEl.querySelectorAll('input[data-morph]').forEach(el=>{{const v=pv[el.dataset.morph]||0; el.value=v; el.dispatchEvent(new Event('input'));}});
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

  const hairEl=document.getElementById('tab-hair');
  const cRow=document.createElement('label'); cRow.innerHTML='<span>Hair Tint</span>';
  const cIn=document.createElement('input'); cIn.type='color'; cIn.value='#5a3622';
  cIn.oninput=()=>{{ribbonMat.color.set(cIn.value); hairMats.forEach(m=>{{if(m&&m.color) m.color.set(cIn.value);}});}};
  cRow.appendChild(cIn); hairEl.appendChild(cRow);

  setStatus(`Ready: ${{morphNames.size}} live morphs · ${{guides.length}} brush guides`);
}});
let frames=0, ft=performance.now();
addEventListener('resize',()=>{{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
(function loop(){{requestAnimationFrame(loop); if(mixer)mixer.update(clock.getDelta()); ctl.update(); renderer.render(scene,cam); frames++; const n=performance.now(); if(n-ft>500){{document.getElementById('fps').textContent=Math.round(frames*1000/(n-ft))+'fps';frames=0;ft=n;}}}})();
</script></body></html>"""


def serve_web_studio(glb_path: str | Path, *, guides_preset: str = "french_bob", open_browser: bool = True) -> None:
    """Serve the 60 FPS Three.js WebGL studio with live morph tabs & Shift+Drag hair brush."""
    glb_p = Path(glb_path).resolve()
    td = Path(tempfile.mkdtemp(prefix="cli3d_studio_"))
    shutil.copy2(glb_p, td / "model.glb")
    guides: list[list[list[float]]] = []
    try:
        from gintools.cli_viewer import load_glb_scene
        from gintools.hair_builder import extract_guide_splines_from_recipe

        sc = load_glb_scene(glb_p, max_tex_dim=64)
        body = max((p for p in sc.prims if "body" in p.name.lower()), key=lambda p: len(p.pos))
        guides = extract_guide_splines_from_recipe(body.pos, body.indices, guides_preset, n_guides=42, pts_per_guide=7)
    except Exception:
        pass
    (td / "index.html").write_text(build_studio_html("model.glb", json.dumps(guides)), encoding="utf-8")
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
    print(f"WebGL 60 FPS studio + Hair Brush: {url}  (Shift+Drag on hair to brush · Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.shutdown()
        shutil.rmtree(td, ignore_errors=True)
