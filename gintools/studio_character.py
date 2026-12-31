"""Unified 1-Command Studio Character Pipeline (`gintools/studio_character.py`).

Links the entire native Prometheus 3D character stack into ONE clean CLI & Python API:
  1. Optional `--image <concept.png>` -> `scripts/hunyuan3d_cli.py --no-texture` reference mesh
  2. Uncropped artist-sculpted CC0 rig + wardrobe (`studio_female_base.py` / `studio_male_base.py`)
     with optional `--custom-ref <mesh.glb|obj>` encoded as the 27th live `custom_fit` morph (`0..1`)
  3. Quaternius UAL animation retargeting (`anim_retarget.py` -> 6 game-ready clips, 53/53 bones)
  4. Automated QA audit (`audit_character_glb` -> PASS/WARN/FAIL + JSON sidecar `<out>.studio.json`)
  5. Optional `--view` to open directly inside interactive WebGL Studio v5!

Examples:
  # Discover all genders, hairstyles, beards, outfits, presets & animation clips
  python3 -m gintools.studio_character --list-presets

  # Build animated male hero wrapped onto an external/Hunyuan3D mesh
  python3 -m gintools.studio_character --gender male --custom-ref /tmp/tri_m_heavy.glb \
      --custom-strength 0.9 --out /tmp/male_custom_anim.glb

  # Full Concept Image -> Hunyuan3D -> Female Studio Base -> UAL Anims -> Launch Studio
  python3 -m gintools.studio_character --gender female --image /path/to/concept.png \
      --out /tmp/heroine_anim.glb --view
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UAL_GLTF = REPO_ROOT / "assets" / "library" / "anims" / "quaternius_ual" / "glTF" / "AnimationLibrary_Godot_Standard.gltf"
DEFAULT_CLIPS = "Idle_Loop,Walk_Loop,Sprint_Loop,Jump_Start,Sword_Attack,Crouch_Fwd_Loop"


def list_studio_catalog() -> dict[str, Any]:
    """Return a machine-readable catalog of everything supported by the Studio pipeline."""
    from gintools.face_sliders import FACE_PRESETS, FACE_SLIDERS

    return {
        "genders": ("female", "male"),
        "default_clips": DEFAULT_CLIPS.split(","),
        "ual_source": str(DEFAULT_UAL_GLTF),
        "ual_available": DEFAULT_UAL_GLTF.is_file(),
        "hunyuan_cli": str(REPO_ROOT / "scripts" / "hunyuan3d_cli.py"),
        "face_sliders": list(FACE_SLIDERS),
        "face_presets": sorted(FACE_PRESETS.keys()),
        "female": {
            "builder": "gintools/studio_female_base.py",
            "hair_presets": ["Hair", "HairBob", "HairFrenchBraid", "HairDoubleBraid", "HairBun", "HairAnime"],
            "beard_presets": [],
            "outfits": ["naked", "lingerie", "bodysuit", "dress", "glam", "all"],
            "body_presets": ["default", "petite", "slim_flat", "athletic", "slim_curvy", "hourglass", "bombshell", "pear", "voluptuous", "tall_model"],
            "meshes": 22,
            "base_morphs": 26,
            "custom_ref_morphs": 27,
        },
        "male": {
            "builder": "gintools/studio_male_base.py",
            "hair_presets": ["Hair", "HairMessy", "HairSpiky", "HairLayered", "HairShaggy", "HairBun"],
            "beard_presets": ["BeardMustache", "BeardScruffy", "BeardGoatee", "BeardShort", "BeardViking"],
            "outfits": ["naked", "boxers", "compression", "casual", "rugged", "suit", "all"],
            "body_presets": ["default", "lean", "athletic", "swimmer", "v_taper", "hero", "muscular", "powerlifter", "brawler", "heavy", "tall"],
            "meshes": 26,
            "base_morphs": 26,
            "custom_ref_morphs": 27,
        },
    }


def _resolve_hunyuan_python() -> str:
    env_py = os.environ.get("GIN_HUNYUAN3D_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    for cand in (
        Path.home() / ".venvs" / "hunyuan3d" / "bin" / "python",
        Path.home() / "Hunyuan3D-2.1" / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def _run_hunyuan_silhouette(image_path: Path, out_ref_glb: Path, *, steps: int = 24, timeout: int = 600) -> Path:
    cli = REPO_ROOT / "scripts" / "hunyuan3d_cli.py"
    if not cli.is_file():
        raise FileNotFoundError(f"hunyuan3d_cli.py not found at {cli}")
    py_bin = _resolve_hunyuan_python()
    cmd = [
        py_bin,
        str(cli),
        "--image",
        str(image_path),
        "--no-texture",
        "--steps",
        str(steps),
        "--out",
        str(out_ref_glb),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_ref_glb.is_file():
        raise RuntimeError(f"Hunyuan3D silhouette generation failed: {(proc.stderr or proc.stdout)[-800:]}")
    return out_ref_glb


def build_studio_character(
    out_glb: str | Path,
    *,
    gender: str = "female",
    out_base_glb: str | Path | None = None,
    custom_ref: str | Path | None = None,
    custom_strength: float = 1.0,
    image_path: str | Path | None = None,
    hunyuan_steps: int = 24,
    animate: bool = True,
    clips: str = DEFAULT_CLIPS,
    anim_source: str | Path = DEFAULT_UAL_GLTF,
    audit: bool = True,
    subdiv: int = 1,
    timeout: int = 420,
) -> dict[str, Any]:
    """Run the full Studio character build pipeline and write a `.studio.json` sidecar manifest."""
    g = gender.strip().lower()
    if g not in ("female", "male"):
        raise ValueError(f"Unsupported gender: {gender!r} (expected 'female' or 'male')")
    if custom_ref and image_path:
        raise ValueError("Pass either custom_ref or image_path, not both")

    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    out_p = Path(out_glb).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_p = Path(out_base_glb).expanduser().resolve() if out_base_glb else out_p.with_name(f"{out_p.stem}_base.glb")

    with tempfile.TemporaryDirectory(prefix=f"studio_{g}_") as td:
        td_p = Path(td)
        ref_path: Path | None = None
        ref_origin = "none"
        if image_path:
            img_p = Path(image_path).expanduser().resolve()
            if not img_p.is_file():
                raise FileNotFoundError(f"Concept image not found: {img_p}")
            ref_path = _run_hunyuan_silhouette(img_p, td_p / "hunyuan_ref.glb", steps=hunyuan_steps)
            ref_origin = f"hunyuan_image:{img_p.name}"
        elif custom_ref:
            ref_path = Path(custom_ref).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Custom reference mesh not found: {ref_path}")
            ref_origin = str(ref_path)

        builder_script = REPO_ROOT / "gintools" / ("studio_male_base.py" if g == "male" else "studio_female_base.py")
        build_out = td_p / "pre_anim.glb" if animate else out_p
        cmd_build = [
            blender_bin,
            "--background",
            "--python",
            str(builder_script),
            "--",
            "--out",
            str(build_out),
            "--out-base",
            str(base_p),
            "--subdiv",
            str(subdiv),
        ]
        if ref_path is not None:
            cmd_build.extend(["--custom-ref", str(ref_path), "--custom-strength", str(custom_strength)])
        proc_b = subprocess.run(cmd_build, capture_output=True, text=True, timeout=timeout)
        ok_tag = "STUDIO_MALE_OK" if g == "male" else "STUDIO_FEMALE_OK"
        if proc_b.returncode != 0 or not build_out.is_file():
            raise RuntimeError(f"{builder_script.name} failed: {(proc_b.stderr or proc_b.stdout)[-900:]}")
        build_info: dict[str, Any] = {}
        ok_line = next((ln for ln in reversed(proc_b.stdout.splitlines()) if ok_tag in ln), "")
        if ok_line:
            try:
                build_info = json.loads(ok_line.split(ok_tag, 1)[1].strip())
            except Exception:
                build_info = {}

        anim_info: dict[str, Any] | None = None
        if animate:
            src_p = Path(anim_source).expanduser().resolve()
            if not src_p.is_file():
                raise FileNotFoundError(f"Animation source not found: {src_p}")
            retarget_script = REPO_ROOT / "gintools" / "anim_retarget.py"
            cmd_anim = [
                blender_bin,
                "--background",
                "--python",
                str(retarget_script),
                "--",
                "--target",
                str(build_out),
                "--source",
                str(src_p),
                "--clips",
                clips,
                "--grip",
                "none",
                "--out",
                str(out_p),
            ]
            proc_a = subprocess.run(cmd_anim, capture_output=True, text=True, timeout=timeout)
            if proc_a.returncode != 0 or not out_p.is_file():
                raise RuntimeError(f"anim_retarget.py failed: {(proc_a.stderr or proc_a.stdout)[-900:]}")
            a_line = next((ln for ln in reversed(proc_a.stdout.splitlines()) if "RETARGET_ANIM_OK" in ln), "")
            if a_line:
                try:
                    anim_info = json.loads(a_line.split("RETARGET_ANIM_OK", 1)[1].strip())
                except Exception:
                    anim_info = {"ok": True}

    audit_summary: dict[str, Any] | None = None
    if audit:
        from gintools.character_qa import audit_character_glb

        rep = audit_character_glb(out_p)
        audit_summary = {
            "ok": rep.get("ok"),
            "grade": rep.get("grade"),
            "meshes": rep.get("meshes"),
            "joints": rep.get("joints"),
            "morph_targets": rep.get("morph_targets"),
            "animations": rep.get("animations"),
            "issues": rep.get("issues"),
            "warnings": rep.get("warnings"),
        }

    manifest: dict[str, Any] = {
        "ok": True,
        "gender": g,
        "out": str(out_p),
        "out_base": str(base_p),
        "custom_ref": ref_origin,
        "custom_strength": float(custom_strength) if ref_path else 0.0,
        "launch_cmd": f"~/.gintools/view {out_p} --web",
        "build": build_info,
        "animations": anim_info,
        "audit": audit_summary,
    }
    manifest_p = out_p.with_suffix(".studio.json")
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest"] = str(manifest_p)
    return manifest


def list_attachable_assets() -> dict[str, list[dict[str, str]]]:
    """Scan installed CC0 equipment, helmets, hats & gloves ready to link onto characters."""
    packs_dir = REPO_ROOT / "assets" / "library" / "packs"
    out: dict[str, list[dict[str, str]]] = {}
    for pack in ("equipment01", "hats01", "hats02", "gloves01", "dress01", "shirts01", "pants01", "suits01", "shoes01"):
        pdir = packs_dir / pack
        if not pdir.is_dir():
            continue
        items = []
        for mp in sorted(pdir.rglob("*.mhclo")):
            items.append({"id": mp.stem, "path": str(mp)})
        if items:
            out[pack] = items
    return out


def export_mhclo_to_glb(
    mhclo_path: str | Path,
    out_glb: str | Path,
    *,
    gender: str = "male",
    timeout: int = 120,
) -> Path:
    """Convert any local `.mhclo` asset into a rigged, auto-fitted standalone `.glb` matching Studio base."""
    mp = Path(mhclo_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"mhclo asset not found: {mp}")
    out_p = Path(out_glb).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    is_male = gender.strip().lower() == "male"
    macro_py = (
        "{'gender': 1.0, 'age': 0.38, 'muscle': 0.56, 'weight': 0.48, 'proportions': 0.58, 'height': 0.58, 'cupsize': 0.0, 'firmness': 0.50}"
        if is_male
        else "{'gender': 0.0, 'age': 0.42, 'muscle': 0.42, 'weight': 0.46, 'proportions': 0.64, 'height': 0.50, 'cupsize': 0.48, 'firmness': 0.64}"
    )
    py_expr = f"""
import bpy
from pathlib import Path
import bl_ext.blender_org.mpfb as mpfb_mod
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
m = TargetService.get_default_macro_info_dict()
m.update({macro_py})
h = HumanService.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=m)
rig = HumanService.add_builtin_rig(h, 'game_engine', import_weights=True)
ao = HumanService.add_mhclo_asset({str(mp)!r}, h, asset_type='Clothes', subdiv_levels=0, material_type='GAMEENGINE', set_up_rigging=True, interpolate_weights=True)
if ao is None:
    raise RuntimeError('add_mhclo_asset returned None')
for mat in ao.data.materials:
    if mat and mat.use_nodes:
        nt = mat.node_tree
        bs = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bs and 'Alpha' in bs.inputs:
            a_in = bs.inputs['Alpha']
            if a_in.is_linked:
                src = a_in.links[0].from_socket
                nt.links.remove(a_in.links[0])
                gt = nt.nodes.new('ShaderNodeMath')
                gt.operation = 'GREATER_THAN'
                gt.inputs[1].default_value = 0.45
                nt.links.new(src, gt.inputs[0])
                nt.links.new(gt.outputs[0], a_in)
            else:
                a_in.default_value = 1.0
bpy.ops.object.select_all(action='DESELECT')
if rig is not None:
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
ao.select_set(True)
bpy.ops.export_scene.gltf(filepath={str(out_p)!r}, export_format='GLB', use_selection=True, export_skins=rig is not None, export_yup=True, export_materials='EXPORT')
print('MHCLO_EXPORT_OK ' + {str(out_p)!r})
"""
    proc = subprocess.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"export_mhclo_to_glb failed: {(proc.stderr or proc.stdout)[-700:]}")
    return out_p


def _attach_external_props(glb_in: Path, glb_out: Path, attachments: list[str], *, blender_bin: str, timeout: int = 180) -> list[dict[str, Any]]:
    """Attach external `.glb`/`.obj` props directly onto named rig bones (e.g. `sword.glb:hand_r:1.0`)."""
    specs = []
    for raw in attachments:
        parts = raw.split(":")
        prop_p = Path(parts[0]).expanduser().resolve()
        if not prop_p.is_file():
            raise FileNotFoundError(f"Attachment mesh not found: {prop_p}")
        bone = parts[1] if len(parts) > 1 and parts[1] else "hand_r"
        scale = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        specs.append({"path": str(prop_p), "bone": bone, "scale": scale})
    if not specs:
        return []
    py_expr = f"""
import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_in)!r})
rig = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
specs = {json.dumps(specs)}
attached = []
for sp in specs:
    before = set(bpy.data.objects)
    fp = sp['path']
    if fp.lower().endswith(('.glb', '.gltf')):
        bpy.ops.import_scene.gltf(filepath=fp)
    elif fp.lower().endswith('.obj'):
        bpy.ops.wm.obj_import(filepath=fp)
    new_objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    bone = next((b for b in (rig.data.bones if rig else []) if sp['bone'].lower() in b.name.lower()), None)
    for o in new_objs:
        s = float(sp['scale'])
        o.scale = (o.scale.x * s, o.scale.y * s, o.scale.z * s)
        if rig and bone:
            o.parent = rig
            o.parent_type = 'BONE'
            o.parent_bone = bone.name
            o.location = (0.0, 0.0, 0.0)
        attached.append({{'mesh': o.name, 'bone': bone.name if bone else 'root', 'scale': s}})
bpy.ops.export_scene.gltf(filepath={str(glb_out)!r}, export_format='GLB', export_yup=True, export_skins=True, export_morph=True, export_morph_normal=True)
print('ATTACH_PROPS_OK ' + json.dumps(attached))
"""
    proc = subprocess.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not glb_out.is_file():
        raise RuntimeError(f"Asset attach failed: {(proc.stderr or proc.stdout)[-700:]}")
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "ATTACH_PROPS_OK" in ln), "")
    if line:
        try:
            return json.loads(line.split("ATTACH_PROPS_OK", 1)[1].strip())
        except Exception:
            pass
    return specs


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 1-command Prometheus Studio character builder")
    ap.add_argument("--list-presets", action="store_true", help="Print JSON catalog of genders, hair, beards, outfits, presets & clips")
    ap.add_argument("--list-assets", action="store_true", help="List all installed local CC0 weapons, helmets, hats, clothes & shoes")
    ap.add_argument("--gender", choices=("female", "male"), default="female")
    ap.add_argument("--out", default="", help="Output final GLB path")
    ap.add_argument("--out-base", default="", help="Optional output path for paired naked base GLB")
    ap.add_argument("--custom-ref", default="", help="Optional Hunyuan3D / external GLB or OBJ for 27th `custom_fit` morph")
    ap.add_argument("--custom-strength", type=float, default=1.0, help="Strength multiplier for --custom-ref (0..1.5)")
    ap.add_argument("--image", default="", help="Optional concept PNG -> auto-run Hunyuan3D (--no-texture) -> custom_fit morph")
    ap.add_argument("--hunyuan-steps", type=int, default=24)
    ap.add_argument("--attach", action="append", default=[], help="Attach external .glb/.obj prop as path:bone[:scale] (repeatable)")
    ap.add_argument("--no-anim", action="store_true", help="Skip Quaternius UAL animation retargeting")
    ap.add_argument("--clips", default=DEFAULT_CLIPS)
    ap.add_argument("--anim-source", default=str(DEFAULT_UAL_GLTF))
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--subdiv", type=int, choices=(0, 1, 2), default=1)
    ap.add_argument("--view", action="store_true", help="Launch interactive WebGL Studio v5 after building")
    args = ap.parse_args(argv)

    if args.list_presets:
        print(json.dumps(list_studio_catalog(), indent=2))
        return 0
    if args.list_assets:
        print(json.dumps(list_attachable_assets(), indent=2))
        return 0
    if not args.out:
        ap.error("--out is required unless --list-presets or --list-assets is passed")

    res = build_studio_character(
        args.out,
        gender=args.gender,
        out_base_glb=args.out_base or None,
        custom_ref=args.custom_ref or None,
        custom_strength=args.custom_strength,
        image_path=args.image or None,
        hunyuan_steps=args.hunyuan_steps,
        animate=not args.no_anim,
        clips=args.clips,
        anim_source=args.anim_source,
        audit=not args.no_audit,
        subdiv=args.subdiv,
    )
    if args.attach:
        blender_bin = shutil.which("blender") or "blender"
        out_p = Path(args.out).expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="studio_att_") as td:
            tmp_out = Path(td) / "with_props.glb"
            att_res = _attach_external_props(out_p, tmp_out, args.attach, blender_bin=blender_bin)
            shutil.move(str(tmp_out), str(out_p))
            res["attached"] = att_res
    print("STUDIO_CHARACTER_OK " + json.dumps(res))
    if args.view:
        from gintools.web_studio import serve_web_studio

        serve_web_studio(args.out, open_browser=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
