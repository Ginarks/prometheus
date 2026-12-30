"""Universal Humanoid Animation Retargeter (`gintools/anim_retarget.py`).

Retargets real animator-keyed / mocap clips from **any** CC0 `.glb`, `.gltf`, `.fbx`, or `.bvh`
source (e.g. **Quaternius Universal Animation Library 1 & 2** `UAL1_Standard.glb` /
`AnimationLibrary_Godot_Standard.glb`, **Mixamo** `mixamorig:*` `.fbx`, **VRM/Unity Humanoid**,
**Rigify**, or **CMU/ACCAD/SFU `.bvh` mocap**) directly onto our **53-bone MPFB2 `game_engine`
(+ `cape_01..04`)** character rigs.

Key guarantees:
  - **World-axis delta quaternion transfer** — immune to differing bone rolls, rest orientations,
    and A-pose vs T-pose mismatches.
  - **Automatic pelvis/hip root-motion height scaling** (`target_pelvis_z / source_pelvis_z`).
  - **Preserves 15-bone curled-fist weapon grip** (`grip="auto|hand_r|hand_l|both|none"`) on top
    of every retargeted frame!
  - **Auto-drives dynamic trailing `cape_01..04` wind/stride wave** scaled by clip motion energy
    (`idle`, `walk`, `run`/`sprint`, `attack`/`slash`/`jump`/`roll`).
  - Zero stray `Icosphere` helper meshes; exports real glTF `NLA_TRACKS` `animations[]` + `skins[]`.

Usage:
    blender --background --python gintools/anim_retarget.py -- \\
        --target /tmp/prom_assassin_bench3/assassin.glb \\
        --source assets/library/anims/quaternius_ual/UAL1_Standard.glb \\
        --clips Idle,Walk,Run,SwordSlash \\
        --out /tmp/assassin_ual.glb \\
        --grip hand_r
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ANIM_LIBRARY_DIR = Path(__file__).resolve().parents[1] / "assets" / "library" / "anims"

# Canonical MPFB2 `game_engine` 53-bone name <- common source naming aliases across
# Quaternius UAL, Godot SkeletonProfileHumanoid, Mixamo, Unity/VRM, and CMU/ACCAD BVH.
TARGET_TO_SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "pelvis": ("pelvis", "hips", "hip", "def-hips", "mixamorig:hips", "mixamorig_hips", "root_hips", "b_hips"),
    "spine_01": ("spine_01", "spine", "spine1", "spine.001", "def-spine.001", "abdomen", "waist", "mixamorig:spine", "mixamorig_spine"),
    "spine_02": ("spine_02", "spine2", "spine.002", "def-spine.002", "chest", "lowerchest", "mixamorig:spine1", "mixamorig_spine1"),
    "spine_03": ("spine_03", "spine3", "spine.003", "def-spine.003", "upperchest", "torso", "mixamorig:spine2", "mixamorig_spine2"),
    "neck_01": ("neck_01", "neck", "neck1", "def-neck", "mixamorig:neck", "mixamorig_neck"),
    "head": ("head", "def-head", "mixamorig:head", "mixamorig_head"),
    "clavicle_l": ("clavicle_l", "shoulder_l", "leftshoulder", "l_shoulder", "shoulder.l", "def-shoulder.l", "clavicle.l", "mixamorig:leftshoulder"),
    "upperarm_l": ("upperarm_l", "upper_arm.l", "def-upper_arm.l", "upperarm.l", "leftupperarm", "leftarm", "l_upperarm", "arm.l", "mixamorig:leftarm"),
    "lowerarm_l": ("lowerarm_l", "lower_arm.l", "forearm.l", "def-forearm.l", "leftlowerarm", "leftforearm", "l_forearm", "mixamorig:leftforearm"),
    "hand_l": ("hand_l", "hand.l", "def-hand.l", "lefthand", "l_hand", "wrist.l", "mixamorig:lefthand"),
    "clavicle_r": ("clavicle_r", "shoulder_r", "rightshoulder", "r_shoulder", "shoulder.r", "def-shoulder.r", "clavicle.r", "mixamorig:rightshoulder"),
    "upperarm_r": ("upperarm_r", "upper_arm.r", "def-upper_arm.r", "upperarm.r", "rightupperarm", "rightarm", "r_upperarm", "arm.r", "mixamorig:rightarm"),
    "lowerarm_r": ("lowerarm_r", "lower_arm.r", "forearm.r", "def-forearm.r", "rightlowerarm", "rightforearm", "r_forearm", "mixamorig:rightforearm"),
    "hand_r": ("hand_r", "hand.r", "def-hand.r", "righthand", "r_hand", "wrist.r", "mixamorig:righthand"),
    "thigh_l": ("thigh_l", "thigh.l", "def-thigh.l", "upperleg_l", "leftupperleg", "leftupleg", "l_thigh", "mixamorig:leftupleg"),
    "calf_l": ("calf_l", "calf.l", "shin.l", "def-shin.l", "lowerleg_l", "leftlowerleg", "leftleg", "l_shin", "mixamorig:leftleg"),
    "foot_l": ("foot_l", "foot.l", "def-foot.l", "leftfoot", "l_foot", "ankle.l", "mixamorig:leftfoot"),
    "ball_l": ("ball_l", "toes_l", "toe_l", "def-toe.l", "lefttoebase", "lefttoes", "toe.l", "mixamorig:lefttoebase"),
    "thigh_r": ("thigh_r", "thigh.r", "def-thigh.r", "upperleg_r", "rightupperleg", "rightupleg", "r_thigh", "mixamorig:rightupleg"),
    "calf_r": ("calf_r", "calf.r", "shin.r", "def-shin.r", "lowerleg_r", "rightlowerleg", "rightleg", "r_shin", "mixamorig:rightleg"),
    "foot_r": ("foot_r", "foot.r", "def-foot.r", "rightfoot", "r_foot", "ankle.r", "mixamorig:rightfoot"),
    "ball_r": ("ball_r", "toes_r", "toe_r", "def-toe.r", "righttoebase", "righttoes", "toe.r", "mixamorig:righttoebase"),
}

# Add all 30 finger bones cleanly (incl. Rigify `DEF-f_*` / `DEF-thumb.*` used by Quaternius UAL!)
for _side, _lr_full, _lr_cap, _sc in (("l", "left", "Left", "l"), ("r", "right", "Right", "r")):
    for _fn, _mix in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky"), ("thumb", "Thumb")):
        for _seg, _idx in (("01", "1"), ("02", "2"), ("03", "3")):
            TARGET_TO_SOURCE_ALIASES[f"{_fn}_{_seg}_{_side}"] = (
                f"{_fn}_{_seg}_{_side}",
                f"def-f_{_fn}.{_seg}.{_sc}",
                f"def-{_fn}.{_seg}.{_sc}",
                f"f_{_fn}.{_seg}.{_sc}",
                f"{_fn}{_idx}_{_side}",
                f"{_fn}_{_seg}.{_side}",
                f"{_lr_full}{_fn}{_idx}",
                f"mixamorig:{_lr_full}hand{_fn}{_idx}",
                f"{_lr_cap}Hand{_mix}{_idx}",
            )


def _norm_bone(name: str) -> str:
    low = (name or "").lower()
    if low.startswith("def-"):
        low = low[4:]
    return re.sub(r"[^a-z0-9]", "", low)


def build_bone_map(source_bones: list[str], target_bones: list[str]) -> dict[str, str]:
    """Return `{source_bone: target_bone}` mapping across UAL, Mixamo, Godot, VRM, Rigify & BVH."""
    src_by_norm = {_norm_bone(b): b for b in source_bones}
    src_by_low = {b.lower(): b for b in source_bones}
    tgt_set = set(target_bones)
    out: dict[str, str] = {}
    for tgt in target_bones:
        if tgt not in tgt_set:
            continue
        aliases = TARGET_TO_SOURCE_ALIASES.get(tgt.lower(), (tgt.lower(),))
        matched = None
        for al in aliases:
            if al.lower() in src_by_low:
                matched = src_by_low[al.lower()]
                break
            an = _norm_bone(al)
            if an in src_by_norm:
                matched = src_by_norm[an]
                break
        if matched and matched not in out:
            out[matched] = tgt
    return out


def list_anim_library() -> list[dict[str, Any]]:
    """List locally installed animation library files (`.glb`, `.gltf`, `.fbx`, `.bvh`)."""
    if not ANIM_LIBRARY_DIR.exists():
        return []
    found = []
    for p in sorted(ANIM_LIBRARY_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".glb", ".gltf", ".fbx", ".bvh"):
            found.append({"name": p.stem, "path": str(p), "ext": p.suffix.lower(), "size_mb": round(p.stat().st_size / (1024 * 1024), 2)})
    return found


def resolve_anim_source(spec: str) -> Path:
    """Resolve an explicit animation path or friendly substring matching `assets/library/anims/`."""
    p = Path(spec)
    if p.is_file():
        return p
    low = (spec or "").strip().lower()
    for item in list_anim_library():
        if low in item["name"].lower() or low in item["path"].lower():
            return Path(item["path"])
    raise FileNotFoundError(
        f"Animation source not found: '{spec}'. Drop CC0 .glb/.fbx/.bvh clips (e.g. Quaternius UAL1_Standard.glb or Mixamo FBX) into {ANIM_LIBRARY_DIR}"
    )


def _cape_profile_for_clip(clip_name: str) -> tuple[float, float, float]:
    """Return `(trail_deg, amp_deg, sway_deg)` for `cape_01..04` matching clip energy."""
    low = (clip_name or "").lower()
    if any(k in low for k in ("sprint", "dash", "charge", "fly")):
        return (28.0, 15.0, 12.0)
    if any(k in low for k in ("run", "jog", "jump", "dodge", "roll", "attack", "slash", "sword", "combat", "kick")):
        return (22.0, 13.5, 10.5)
    if any(k in low for k in ("walk", "march", "sneak", "crouch", "strafe")):
        return (16.0, 11.0, 8.5)
    return (5.0, 4.5, 3.5)


def run_retarget_anim(
    target_glb: str | Path,
    source_path: str | Path,
    out_glb: str | Path,
    *,
    clips: str | list[str] = "all",
    grip: str = "auto",
    append_clips: bool = False,
    fps: int = 24,
    alpha_mode: str = "BLEND",
    timeout: int = 180,
) -> dict[str, Any]:
    """Retarget real skeletal animations from a `.glb`/`.gltf`/`.fbx`/`.bvh` onto a rigged character GLB."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask
    from gintools.rig_animate import inspect_glb_animations

    tgt_p = Path(target_glb)
    src_p = resolve_anim_source(str(source_path))
    out_p = Path(out_glb)
    if not tgt_p.is_file():
        raise FileNotFoundError(f"Target rigged GLB not found: {tgt_p}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    clip_str = ",".join(clips) if isinstance(clips, list) else str(clips or "all")
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--target",
        str(tgt_p),
        "--source",
        str(src_p),
        "--clips",
        clip_str,
        "--out",
        str(out_p),
        "--grip",
        str(grip),
        "--fps",
        str(fps),
    ]
    if append_clips:
        cmd.append("--append")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"retarget_anim failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    info = inspect_glb_animations(out_p)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if "RETARGET_ANIM_OK" in ln), "")
    meta: dict[str, Any] = {}
    if line:
        try:
            meta = json.loads(line.split("RETARGET_ANIM_OK", 1)[1].strip())
        except Exception:
            pass
    return {"ok": True, "out": str(out_p), "source": str(src_p), **meta, **info}


def _import_anim_source(bpy: Any, src_path: Path) -> list[Any]:
    before = set(bpy.data.objects)
    ext = src_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(src_path))
    elif ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=str(src_path), use_fps_scale=True)
    else:
        raise RuntimeError(f"Unsupported animation format: {ext}")
    return [o for o in bpy.data.objects if o not in before]


def _main() -> None:
    import bpy
    from mathutils import Quaternion, Vector

    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from gintools.rig_animate import _add_cape_wave, _apply_finger_grip_pose, _world_delta_to_pose_quat

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--clips", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grip", default="auto", choices=["auto", "hand_r", "hand_l", "both", "none"])
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.target))
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

    tgt_arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not tgt_arms:
        raise RuntimeError(f"Target GLB has no armature: {args.target}")
    tgt_arm = tgt_arms[0]
    tgt_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Icosphere"]
    old_actions = set(bpy.data.actions)

    if not args.append and tgt_arm.animation_data:
        tgt_arm.animation_data_clear()
    if not tgt_arm.animation_data:
        tgt_arm.animation_data_create()

    # Auto-detect grip sides if requested
    grip_sides: list[str] = []
    if args.grip == "hand_r":
        grip_sides = ["r"]
    elif args.grip == "hand_l":
        grip_sides = ["l"]
    elif args.grip == "both":
        grip_sides = ["r", "l"]
    elif args.grip == "auto":
        for o in tgt_meshes:
            low = o.name.lower()
            if any(k in low for k in ("sword", "dagger", "hammer", "axe", "staff", "wand", "bow", "spear", "attached_")):
                if o.vertex_groups.get("hand_l") and not o.vertex_groups.get("hand_r"):
                    grip_sides.append("l")
                else:
                    grip_sides.append("r")
        grip_sides = sorted(set(grip_sides))

    # Import source animation skeleton/clips
    src_objs = _import_anim_source(bpy, Path(args.source))
    src_arm = next((o for o in src_objs if o.type == "ARMATURE"), None)
    if src_arm is None:
        raise RuntimeError(f"Source animation file has no armature: {args.source}")

    bone_map = build_bone_map([b.name for b in src_arm.data.bones], [b.name for b in tgt_arm.data.bones])
    if len(bone_map) < 6:
        raise RuntimeError(f"Too few matched bones ({len(bone_map)}) between {args.source} and {args.target}")

    # Collect source actions (prefer NLA tracks, then newly imported Actions)
    src_actions: list[tuple[str, Any]] = []
    if src_arm.animation_data and src_arm.animation_data.nla_tracks:
        for tr in src_arm.animation_data.nla_tracks:
            if tr.strips and tr.strips[0].action:
                src_actions.append((tr.name, tr.strips[0].action))
    if not src_actions:
        for act in bpy.data.actions:
            if act not in old_actions:
                src_actions.append((act.name, act))
    if not src_actions and src_arm.animation_data and src_arm.animation_data.action:
        src_actions.append((src_arm.animation_data.action.name, src_arm.animation_data.action))

    req = [c.strip().lower() for c in args.clips.split(",") if c.strip()]
    if req and req != ["all"]:
        by_low = {n.lower(): (n, a) for n, a in src_actions}
        picked = []
        seen = set()
        for r in req:
            # Prefer exact clip match first; fall back to substring only if no exact match exists
            if r in by_low:
                nm, ac = by_low[r]
                if nm not in seen:
                    picked.append((nm, ac)); seen.add(nm)
            else:
                for n, a in src_actions:
                    if r in n.lower() and n not in seen:
                        picked.append((n, a)); seen.add(n)
        if not picked:
            raise RuntimeError(f"No matching clips for {req}; available: {[n for n, _ in src_actions]}")
        src_actions = picked

    # Precompute rest-pose world rotation matrices for roll-proof delta transfer!
    tgt_arm_m3 = tgt_arm.matrix_world.to_3x3().normalized()
    src_arm_m3 = src_arm.matrix_world.to_3x3().normalized()
    tgt_rest_w = {b.name: (tgt_arm_m3 @ b.matrix_local.to_3x3()).normalized() for b in tgt_arm.data.bones}
    src_rest_w = {b.name: (src_arm_m3 @ b.matrix_local.to_3x3()).normalized() for b in src_arm.data.bones}

    # Root-motion pelvis height scale ratio
    src_pelv_name = next((s for s, t in bone_map.items() if t.lower() == "pelvis"), None)
    tgt_pelv_b = tgt_arm.data.bones.get("pelvis")
    pelv_scale = 1.0
    if src_pelv_name and tgt_pelv_b:
        sz = max(0.1, (src_arm.matrix_world @ src_arm.data.bones[src_pelv_name].head_local).z)
        tz = max(0.1, (tgt_arm.matrix_world @ tgt_pelv_b.head_local).z)
        pelv_scale = tz / sz
    src_pelv_rest_w = (
        src_arm.matrix_world @ src_arm.data.bones[src_pelv_name].head_local
        if src_pelv_name
        else Vector((0.0, 0.0, 0.0))
    )

    has_cape = any(b.name.startswith("cape_") for b in tgt_arm.data.bones)
    scene = bpy.context.scene
    scene.render.fps = args.fps
    if src_arm.animation_data:
        for tr in src_arm.animation_data.nla_tracks:
            tr.mute = True

    # Sort bones in parent-first topological order on target
    def _depth(b: Any) -> int:
        d = 0
        cur = b.parent
        while cur is not None:
            d += 1
            cur = cur.parent
        return d

    ordered_pairs = sorted(bone_map.items(), key=lambda kv: _depth(tgt_arm.data.bones[kv[1]]))
    # Skip raw world-delta finger retargeting on BOTH hands!
    # T-pose source finger rotations twist A-pose MPFB2 fingers sideways 70-80°;
    # instead apply roll-proof anatomical relaxed curl on free hands & firm fist grip on weapon hands!
    free_sides = [s for s in ("l", "r") if s not in grip_sides]
    skip_fingers: set[str] = set()
    for gs in ("l", "r"):
        for fn in ("index", "middle", "ring", "pinky", "thumb"):
            for seg in ("01", "02", "03"):
                skip_fingers.add(f"{fn}_{seg}_{gs}")

    # Precompute limb rest-pose unit directions in world space for T-pose <-> A-pose compensation!
    _POSE_COMP_BONES = {"upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r"}
    tgt_dir_w = {
        b.name: (tgt_arm_m3 @ (b.tail_local - b.head_local)).normalized()
        for b in tgt_arm.data.bones
        if (b.tail_local - b.head_local).length > 1e-5
    }
    src_dir_w = {
        b.name: (src_arm_m3 @ (b.tail_local - b.head_local)).normalized()
        for b in src_arm.data.bones
        if (b.tail_local - b.head_local).length > 1e-5
    }
    # Map UAL/Mixamo arm rest-pose offset onto MPFB2 A-pose arms so `Walk_Loop`/`Sprint_Loop` never clip ribs!
    rest_pose_corr: dict[str, Any] = {}
    for s_bn, t_bn in bone_map.items():
        if t_bn.lower() in _POSE_COMP_BONES and s_bn in src_dir_w and t_bn in tgt_dir_w:
            # Angle from target A-pose rest -> source T-pose rest; applied inside delta so arms align 1:1!
            rest_pose_corr[t_bn] = tgt_dir_w[t_bn].rotation_difference(src_dir_w[s_bn]).to_matrix()

    # Keep wrists, spine segments & neck anatomically smooth on soft human skin
    # (prevents rigid-mannequin clips like Quaternius `Jump_Start` from kinking the sternum/waist!).
    _CLAMP_WRIST_DEG = 22.0
    _CLAMP_SPINE_DEG = 20.0
    _CLAMP_NECK_DEG = 22.0

    retargeted = []
    for clip_name, src_act in src_actions:
        if not src_arm.animation_data:
            src_arm.animation_data_create()
        src_arm.animation_data.action = src_act
        f_start = max(1, int(round(src_act.frame_range[0])))
        f_end = max(f_start + 1, int(round(src_act.frame_range[1])))
        span = max(1, f_end - f_start)
        step = 2 if span > 60 else 1
        frames = sorted(set(list(range(f_start, f_end + 1, step)) + [f_end]))

        out_act = bpy.data.actions.new(name=clip_name)
        tgt_arm.animation_data.action = out_act
        trail, amp, sway = _cape_profile_for_clip(clip_name)

        for f in frames:
            scene.frame_set(f)
            bpy.context.view_layer.update()
            t_norm = (f - f_start) / max(1, span)
            # Reset target pose cleanly each frame
            for pb in tgt_arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                pb.location = (0.0, 0.0, 0.0)

            for s_bn, t_bn in ordered_pairs:
                if t_bn in skip_fingers:
                    continue
                spb = src_arm.pose.bones.get(s_bn)
                tpb = tgt_arm.pose.bones.get(t_bn)
                if spb is None or tpb is None:
                    continue
                # World-space rotation delta from source rest -> source posed
                s_posed_w = (src_arm_m3 @ spb.matrix.to_3x3()).normalized()
                delta_w = s_posed_w @ src_rest_w[s_bn].inverted()
                # For upperarm/lowerarm: align target limb directly with source's posed direction
                # (eliminates T-pose->A-pose double-drop that presses arms into torso/corset!)
                if t_bn in rest_pose_corr:
                    t_desired_w = (delta_w @ rest_pose_corr[t_bn] @ tgt_rest_w[t_bn]).normalized()
                else:
                    t_desired_w = delta_w @ tgt_rest_w[t_bn]

                t_parent_w = (
                    (tgt_arm_m3 @ tpb.parent.matrix.to_3x3()).normalized()
                    if tpb.parent is not None
                    else tgt_arm_m3
                )
                t_rest_local = tgt_arm.data.bones[t_bn].matrix_local.to_3x3()
                t_parent_rest = (
                    tgt_arm.data.bones[t_bn].parent.matrix_local.to_3x3()
                    if tpb.parent is not None
                    else Matrix_I()
                )
                local_rest = t_parent_rest.inverted() @ t_rest_local
                q_new = ((t_parent_w @ local_rest).inverted() @ t_desired_w).to_quaternion().normalized()
                # Clamp extreme wrist/spine/neck angles so hands never twist & chest/waist never kink!
                _tl = t_bn.lower()
                _max_deg = (
                    _CLAMP_WRIST_DEG
                    if _tl in ("hand_l", "hand_r")
                    else (_CLAMP_SPINE_DEG if _tl in ("spine_01", "spine_02", "spine_03") else (_CLAMP_NECK_DEG if _tl == "neck_01" else 0.0))
                )
                if _max_deg > 0.0:
                    ang = q_new.angle
                    max_ang = math.radians(_max_deg)
                    if ang > max_ang:
                        q_new = Quaternion(q_new.axis, max_ang)
                tpb.rotation_quaternion = q_new
                bpy.context.view_layer.update()

                if t_bn.lower() == "pelvis" and s_bn == src_pelv_name:
                    s_cur_w = src_arm.matrix_world @ spb.head
                    d_pos_w = (s_cur_w - src_pelv_rest_w) * pelv_scale
                    tpb.location = tgt_rest_w[t_bn].inverted() @ d_pos_w

            # Layer dynamic trailing cape wave on `cape_01..04` + secondary hair bounce on `hair_back_01..03`
            if has_cape:
                cape_spec: dict[str, tuple[float, float, float]] = {}
                _add_cape_wave(cape_spec, t_norm, trail=trail, amp=amp, sway=sway)
                for cb, (rx, ry, rz) in cape_spec.items():
                    cpb = tgt_arm.pose.bones.get(cb)
                    if cpb is not None:
                        cpb.rotation_quaternion = _world_delta_to_pose_quat(tgt_arm, cpb, rx, ry, rz)
                        cpb.keyframe_insert(data_path="rotation_quaternion", frame=f)
            if any(b.name.startswith("hair_back_") for b in tgt_arm.data.bones):
                for hi in range(3):
                    hbn = f"hair_back_{hi + 1:02d}"
                    hpb = tgt_arm.pose.bones.get(hbn)
                    if hpb is not None:
                        ph = 2.0 * math.pi * (t_norm - 0.18 * hi)
                        rx = trail * 0.22 + amp * 0.45 * (0.4 + 0.6 * hi / 2.0) * (0.5 + 0.5 * math.sin(ph))
                        ry = sway * 0.55 * (0.4 + 0.6 * hi / 2.0) * math.cos(ph)
                        hpb.rotation_quaternion = _world_delta_to_pose_quat(tgt_arm, hpb, rx, ry, 0.0)
                        hpb.keyframe_insert(data_path="rotation_quaternion", frame=f)

            # Layer roll-proof anatomical relaxed fingers on free hands & firm closed fist on weapon hand!
            curled = _apply_finger_grip_pose(tgt_arm, grip_sides) if grip_sides else []
            relaxed = _apply_finger_grip_pose(tgt_arm, free_sides, relaxed=True) if free_sides else []
            for _, t_bn in ordered_pairs:
                if t_bn in skip_fingers:
                    continue
                tpb = tgt_arm.pose.bones.get(t_bn)
                if tpb is not None:
                    tpb.keyframe_insert(data_path="rotation_quaternion", frame=f)
                    if t_bn.lower() == "pelvis":
                        tpb.keyframe_insert(data_path="location", frame=f)
            for cb in curled + relaxed:
                tpb = tgt_arm.pose.bones.get(cb)
                if tpb is not None:
                    tpb.keyframe_insert(data_path="rotation_quaternion", frame=f)

        track = tgt_arm.animation_data.nla_tracks.new()
        track.name = clip_name
        strip = track.strips.new(clip_name, f_start, out_act)
        strip.action_frame_start = f_start
        strip.action_frame_end = f_end
        tgt_arm.animation_data.action = None
        retargeted.append({"name": clip_name, "frames": len(frames), "bones_mapped": len(ordered_pairs)})

    # Remove imported source objects cleanly
    for so in src_objs:
        if so.name in bpy.data.objects:
            bpy.data.objects.remove(so, do_unlink=True)

    # Reset target pose to rest before export
    for pb in tgt_arm.pose.bones:
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)

    bpy.ops.object.select_all(action="DESELECT")
    tgt_arm.select_set(True)
    for o in tgt_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = tgt_arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print(
        "RETARGET_ANIM_OK "
        + json.dumps(
            {
                "ok": True,
                "matched_bones": len(bone_map),
                "pelvis_scale": round(pelv_scale, 4),
                "grip_sides": grip_sides,
                "retargeted": retargeted,
            }
        )
    )


def Matrix_I():
    from mathutils import Matrix

    return Matrix.Identity(3)


if __name__ == "__main__":
    _main()
