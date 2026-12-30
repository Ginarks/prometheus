"""Procedural Skeletal Animation Clip Baker for 53-Bone Rigged GLBs (`gintools/rig_animate.py`).

Bakes real looping glTF skeletal animation clips (`animations[]`) directly onto any MPFB2 or
`hybrid_outfit` 53-bone `game_engine` character GLB using world-axis delta rotations converted
cleanly into each pose bone's local rest space (so bone roll differences never break poses!).

Supported clips (combine with commas, e.g. `idle_breathe,walk_cycle,combat_ready,rom_test`):
  - `idle_breathe`  — subtle breathing chest expansion, natural sway, soft head scan (60f loop)
  - `walk_cycle`    — full stride cycle with counter-rotating spine, knee bend & arm swing (32f loop)
  - `combat_ready`  — heroic stance with guard arms, weight shift, slight head tilt (48f loop)
  - `head_look`     — clean left/right/up/down head turn verifying zero skull/face squash (48f loop)
  - `wave`          — friendly right-arm wave + slight torso lean (48f loop)
  - `rom_test`      — `BYORig`-style Range-of-Motion stress test (head, shoulders, elbows, hips, knees) (60f)

Usage:
    blender --background --python gintools/rig_animate.py -- \\
        --in /tmp/hybrid_v15_rigged.glb \\
        --clips idle_breathe,walk_cycle,combat_ready,rom_test \\
        --out /tmp/hybrid_v15_animated.glb
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

CLIP_PRESETS: tuple[str, ...] = (
    "idle_breathe",
    "walk_cycle",
    "combat_ready",
    "head_look",
    "wave",
    "rom_test",
)


def inspect_glb_animations(path: str | Path) -> dict[str, Any]:
    """Quick binary glTF chunk inspection confirming `skins[]` and `animations[]` exist."""
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return {"ok": False, "error": "not a binary GLB"}
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        return {"ok": False, "error": "missing JSON chunk"}
    doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    anims = [a.get("name", f"anim_{i}") for i, a in enumerate(doc.get("animations", []))]
    skins = len(doc.get("skins", []))
    joints = sum(len(s.get("joints", [])) for s in doc.get("skins", []))
    return {"ok": True, "animations": anims, "skin_count": skins, "joint_count": joints}


def run_rig_anim(
    in_glb: str | Path,
    clips: str | list[str],
    out_glb: str | Path,
    *,
    fps: int = 24,
    grip: str = "auto",
    alpha_mode: str = "BLEND",
    timeout: int = 120,
) -> dict[str, Any]:
    """Bake one or more procedural skeletal animation clips into a rigged GLB."""
    from gintools.hair_card_atlas import patch_glb_hair_alpha_mask

    in_p = Path(in_glb)
    out_p = Path(out_glb)
    if not in_p.is_file():
        raise FileNotFoundError(f"Input GLB not found: {in_p}")
    clip_list = [c.strip().lower() for c in (clips.split(",") if isinstance(clips, str) else clips) if c.strip()]
    if not clip_list:
        raise ValueError(f"No clips specified; choose from: {', '.join(CLIP_PRESETS)}")
    unknown = [c for c in clip_list if c not in CLIP_PRESETS]
    if unknown:
        raise ValueError(f"Unknown clip(s): {', '.join(unknown)}; valid: {', '.join(CLIP_PRESETS)}")
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")

    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--in",
        str(in_p),
        "--clips",
        ",".join(clip_list),
        "--out",
        str(out_p),
        "--fps",
        str(fps),
        "--grip",
        str(grip),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"rig_anim failed: {(proc.stderr or proc.stdout)[-400:]}")
    patch_glb_hair_alpha_mask(out_p, cutoff=0.14, alpha_mode=alpha_mode)
    verify = inspect_glb_animations(out_p)
    return {"ok": True, "out": str(out_p), "fps": fps, "requested_clips": clip_list, **verify}


def _world_delta_to_pose_quat(arm: Any, pb: Any, wx_deg: float, wy_deg: float, wz_deg: float):
    """Convert world-axis Euler delta degrees into `pb.rotation_quaternion` relative to rest pose."""
    from mathutils import Euler, Matrix

    if abs(wx_deg) < 1e-4 and abs(wy_deg) < 1e-4 and abs(wz_deg) < 1e-4:
        return Matrix.Identity(3).to_quaternion()
    w_rot = Euler((math.radians(wx_deg), math.radians(wy_deg), math.radians(wz_deg)), "XYZ").to_matrix()
    rest_m = (arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()).normalized()
    local_rot = rest_m.inverted() @ w_rot @ rest_m
    return local_rot.to_quaternion()


def _pose_frame(arm: Any, spec: dict[str, tuple[float, float, float]], pelvis_dz: float = 0.0) -> None:
    """Apply world-axis delta rotations across named pose bones."""
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        if pb.name in spec:
            rx, ry, rz = spec[pb.name]
            pb.rotation_quaternion = _world_delta_to_pose_quat(arm, pb, rx, ry, rz)
        else:
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    pelv = arm.pose.bones.get("pelvis")
    if pelv is not None and abs(pelvis_dz) > 1e-5:
        rest_m = (arm.matrix_world.to_3x3() @ pelv.bone.matrix_local.to_3x3()).normalized()
        from mathutils import Vector

        pelv.location = rest_m.inverted() @ Vector((0.0, 0.0, pelvis_dz))


def _eval_clip(name: str, t: float, *, arm_drop: float = 34.0) -> tuple[dict[str, tuple[float, float, float]], float]:
    """Return `(world_euler_deltas_by_bone, pelvis_dz)` for normalized loop phase `t in [0, 1]`.

    `arm_drop` auto-adapts to skeleton rest pose: `34°` lowers horizontal T-pose arms to a natural
    hang, while `0°` keeps native MPFB2 A-pose arms from clipping into the hips!
    """
    s = math.sin(2.0 * math.pi * t)
    c = math.cos(2.0 * math.pi * t)
    s2 = math.sin(4.0 * math.pi * t)
    ad = float(arm_drop)
    if name == "idle_breathe":
        spec = {
            "spine_01": (-1.5 * s, 0.0, 1.5 * c),
            "spine_02": (-2.0 * s, 0.0, 0.0),
            "spine_03": (-1.5 * s, 0.0, -1.2 * c),
            "neck_01": (1.2 * s, 0.0, 2.5 * s),
            "head": (1.5 * s, 0.0, 7.0 * math.sin(2.0 * math.pi * t - 0.5)),
            "clavicle_l": (0.0, 2.5 * s, 0.0),
            "clavicle_r": (0.0, -2.5 * s, 0.0),
            "upperarm_l": (0.0, ad + 2.0 * s, -6.0),
            "upperarm_r": (0.0, -ad - 2.0 * s, 6.0),
            "lowerarm_l": (0.0, 4.0 if ad > 10 else 0.0, -14.0),
            "lowerarm_r": (0.0, -4.0 if ad > 10 else 0.0, 14.0),
        }
        _add_cape_wave(spec, t, trail=5.0, amp=4.5, sway=3.5)
        return spec, 0.008 * s

    if name == "walk_cycle":
        # Lively adventurer stride: double-freq bounce bob, hip roll/twist, counter-rotating ribcage,
        # expressive arm drive, head stabilization, and trailing cape bounce!
        ph = 2.0 * math.pi * t
        s = math.sin(ph)
        c = math.cos(ph)
        s2 = math.sin(2.0 * ph)
        c2 = math.cos(2.0 * ph)
        thigh_amp = 31.0
        knee_l = max(0.0, -math.sin(ph + 0.55)) * 46.0 + 5.0
        knee_r = max(0.0, math.sin(ph + 0.55)) * 46.0 + 5.0
        spec = {
            "pelvis": (-4.0 - 2.0 * c2, 6.0 * s, 9.5 * s),
            "spine_01": (-3.5 + 1.5 * c2, -4.0 * s, -6.5 * s),
            "spine_02": (-2.0, -2.5 * s, -5.0 * s),
            "spine_03": (-1.5, -2.0 * s, -4.5 * s),
            "neck_01": (2.5, 1.5 * s, 3.0 * s),
            "head": (4.5 + 1.5 * s2, 1.5 * c, 4.0 * s),
            "clavicle_l": (0.0, 2.5 * s, -3.5 * s),
            "clavicle_r": (0.0, -2.5 * s, -3.5 * s),
            "thigh_l": (-thigh_amp * s - 2.0, 2.0 * s, 0.0),
            "thigh_r": (thigh_amp * s - 2.0, 2.0 * s, 0.0),
            "calf_l": (knee_l, 0.0, 0.0),
            "calf_r": (knee_r, 0.0, 0.0),
            "foot_l": (-16.0 * c + 4.0 * s, 0.0, 0.0),
            "foot_r": (16.0 * c - 4.0 * s, 0.0, 0.0),
            "ball_l": (12.0 * max(0.0, -c), 0.0, 0.0),
            "ball_r": (12.0 * max(0.0, c), 0.0, 0.0),
            "upperarm_l": (0.0, ad + (3.0 if ad > 10 else -5.0), 26.0 * s),
            "upperarm_r": (0.0, -ad - (3.0 if ad > 10 else -5.0), 24.0 * s),
            "lowerarm_l": (0.0, 4.0 if ad > 10 else 0.0, -22.0 - 16.0 * max(0.0, -s)),
            "lowerarm_r": (0.0, -4.0 if ad > 10 else 0.0, 14.0 + 12.0 * max(0.0, s)),
        }
        _add_cape_wave(spec, t, trail=20.0, amp=13.5, sway=10.5)
        return spec, 0.022 * s2 - 0.012

    if name == "combat_ready":
        spec = {
            "pelvis": (-5.0, 0.0, -14.0 + 3.0 * s),
            "spine_01": (-5.0 + 1.5 * s, 0.0, 8.0),
            "spine_03": (-4.0 + 1.5 * s, 0.0, 10.0),
            "head": (6.0, 2.5 * s, -12.0),
            "thigh_l": (-16.0, -5.0, 0.0),
            "calf_l": (22.0, 0.0, 0.0),
            "thigh_r": (12.0, 5.0, 0.0),
            "calf_r": (20.0, 0.0, 0.0),
            "upperarm_l": (0.0, (28.0 if ad > 10 else -8.0) + 2.5 * s, -20.0 if ad > 10 else -12.0),
            "lowerarm_l": (0.0, 6.0 if ad > 10 else 0.0, -28.0 if ad > 10 else -10.0),
            "upperarm_r": (0.0, (-36.0 if ad > 10 else -6.0) - 2.5 * s, 10.0 if ad > 10 else 6.0),
            "lowerarm_r": (0.0, -4.0 if ad > 10 else 0.0, 12.0 if ad > 10 else 4.0),
        }
        _add_cape_wave(spec, t, trail=20.0, amp=9.5, sway=7.0)
        return spec, -0.032 + 0.010 * s

    if name == "head_look":
        spec = {
            "neck_01": (-6.0 * s2, 4.0 * c, 12.0 * s),
            "head": (-10.0 * s2, 6.0 * c, 28.0 * s),
            "spine_03": (-2.0 * s, 0.0, 5.0 * s),
            "upperarm_l": (0.0, ad, -6.0),
            "upperarm_r": (0.0, -ad, 6.0),
        }
        _add_cape_wave(spec, t, trail=4.0, amp=4.0, sway=3.0)
        return spec, 0.0

    if name == "wave":
        spec = {
            "spine_02": (0.0, -4.0 - 2.0 * s, 0.0),
            "head": (3.0, 5.0, -8.0),
            "upperarm_r": (0.0, -ad, 10.0),
            "lowerarm_r": (0.0, -6.0 if ad > 10 else 0.0, 14.0),
            "upperarm_l": (0.0, (-28.0 if ad > 10 else -68.0) + 6.0 * s, -18.0),
            "lowerarm_l": (0.0, -18.0 + 24.0 * s, -22.0),
        }
        _add_cape_wave(spec, t, trail=6.0, amp=5.0, sway=4.0)
        return spec, 0.0

    # rom_test — BYORig-style full joint sweep
    spec = {
        "head": (-12.0 * s2, 8.0 * c, 32.0 * s),
        "neck_01": (-5.0 * s2, 0.0, 10.0 * s),
        "spine_02": (-6.0 * s, 5.0 * c, 12.0 * s),
        "upperarm_l": (0.0, (26.0 if ad > 10 else -12.0) + 18.0 * s, -18.0 * (0.5 - 0.5 * c)),
        "upperarm_r": (0.0, (-26.0 if ad > 10 else 12.0) - 18.0 * s, 18.0 * (0.5 - 0.5 * c)),
        "lowerarm_l": (0.0, 4.0 if ad > 10 else 0.0, -26.0 * (0.5 - 0.5 * c)),
        "lowerarm_r": (0.0, -4.0 if ad > 10 else 0.0, 26.0 * (0.5 - 0.5 * c)),
        "thigh_l": (-22.0 * s, 0.0, 0.0),
        "thigh_r": (22.0 * s, 0.0, 0.0),
        "calf_l": (28.0 * max(0.0, s), 0.0, 0.0),
        "calf_r": (28.0 * max(0.0, -s), 0.0, 0.0),
    }
    _add_cape_wave(spec, t, trail=14.0, amp=12.0, sway=12.0)
    return spec, -0.015 * abs(s)


def _add_cape_wave(spec: dict[str, tuple[float, float, float]], t: float, *, trail: float, amp: float, sway: float) -> None:
    """Phase-lagged trailing wind/stride wave along `cape_01..cape_04` (ignored cleanly if no cape bones exist!)."""
    for i in range(4):
        bn = f"cape_{i + 1:02d}"
        ph = 2.0 * math.pi * (t - 0.14 * i)
        # Positive X rotates `-Z` hanging cape BACKWARD toward `+Y` (clear of legs & calves!).
        rx = (trail * (0.45 if i == 0 else 0.22)) + amp * (0.5 + 0.5 * i / 3.0) * (0.5 + 0.5 * math.sin(ph))
        ry = sway * (0.4 + 0.6 * i / 3.0) * math.cos(ph)
        spec[bn] = (rx, ry, 0.0)


_CLIP_FRAMES: dict[str, int] = {
    "idle_breathe": 60,
    "walk_cycle": 32,
    "combat_ready": 48,
    "head_look": 48,
    "wave": 48,
    "rom_test": 60,
}


def _apply_finger_grip_pose(arm: Any, sides: list[str], *, relaxed: bool = False) -> list[str]:
    """Curl all 15 finger phalanx bones (`index/middle/ring/pinky/thumb_01..03`) using pure rotations (zero stretching!).

    When `relaxed=True`, applies a gentle natural open-hand curve for the free off-hand.
    """
    import bpy
    from mathutils import Quaternion, Vector

    curled: list[str] = []
    if relaxed:
        curl_angles: dict[str, tuple[float, float, float]] = {
            "index": (14.0, 20.0, 14.0),
            "middle": (18.0, 24.0, 16.0),
            "ring": (22.0, 28.0, 18.0),
            "pinky": (26.0, 32.0, 20.0),
            "thumb": (12.0, 14.0, 10.0),
        }
    else:
        curl_angles = {
            "index": (74.0, 84.0, 56.0),
            "middle": (78.0, 88.0, 60.0),
            "ring": (82.0, 90.0, 62.0),
            "pinky": (84.0, 90.0, 64.0),
            "thumb": (48.0, 54.0, 32.0),
        }
    arm_m3 = arm.matrix_world.to_3x3().normalized()
    for side in sides:
        hb = arm.pose.bones.get(f"hand_{side}")
        i1 = arm.pose.bones.get(f"index_01_{side}")
        p1 = arm.pose.bones.get(f"pinky_01_{side}")
        if not (hb and i1 and p1):
            continue
        # Live hand-frame vectors after arm pose (so curls work at ANY arm angle!)
        bpy.context.view_layer.update()
        h_w = arm.matrix_world @ hb.head
        fwd = ((arm.matrix_world @ i1.head) - h_w).normalized()
        across = ((arm.matrix_world @ p1.head) - (arm.matrix_world @ i1.head)).normalized()
        # Use thumb position relative to palm to detect palm-facing normal reliably at ANY pose!
        t1 = arm.pose.bones.get(f"thumb_01_{side}")
        palm_n = fwd.cross(across).normalized()
        if t1 is not None:
            t_dir = (arm.matrix_world @ t1.tail) - (arm.matrix_world @ t1.head)
            if palm_n.dot(t_dir) < 0.0:
                palm_n = -palm_n
        elif palm_n.z > 0.0:
            palm_n = -palm_n
        # Natural wrap around sword handle (`index..pinky` curl inward, `thumb` opposes across front!)
        curl_axis_w = fwd.cross(palm_n).normalized()
        thumb_axis_w = (-fwd * 0.42 + curl_axis_w * 0.90).normalized()

        # Apply sequentially parent -> child (`01 -> 02 -> 03`) via `rotation_quaternion` ONLY!
        # Blender's FK hierarchy keeps every bone length 100% locked — zero translation drift / rubber-banding!
        for fn, angs in curl_angles.items():
            ax_w = thumb_axis_w if fn == "thumb" else curl_axis_w
            sign_t = -1.0 if fn == "thumb" else 1.0
            for seg_i, seg in enumerate(("01", "02", "03")):
                pb = arm.pose.bones.get(f"{fn}_{seg}_{side}")
                if pb is None:
                    continue
                pb.rotation_mode = "QUATERNION"
                # Express `ax_w` inside `pb`'s current world orientation -> exact bone-local curl axis!
                pb_rot_w = (arm_m3 @ pb.matrix.to_3x3()).normalized()
                ax_local = (pb_rot_w.inverted() @ ax_w).normalized()
                q_local = Quaternion(ax_local, math.radians(angs[seg_i] * sign_t))
                pb.rotation_quaternion = (pb.rotation_quaternion @ q_local).normalized()
                bpy.context.view_layer.update()
                curled.append(pb.name)
    return curled


def _main() -> None:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--grip", default="auto", choices=["auto", "hand_r", "hand_l", "both", "none"])
    args = ap.parse_args(argv)

    clip_list = [c.strip().lower() for c in args.clips.split(",") if c.strip()]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.inp))

    # Strip Blender's stray bone-shape helper mesh if present
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name == "Icosphere" and len(o.data.vertices) <= 42:
            bpy.data.objects.remove(o, do_unlink=True)

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError(f"No armature found in {args.inp}")
    arm = arms[0]

    # Auto-detect weapon hand for real articulated closed-fist grip!
    grip_sides: list[str] = []
    if args.grip == "hand_r":
        grip_sides = ["r"]
    elif args.grip == "hand_l":
        grip_sides = ["l"]
    elif args.grip == "both":
        grip_sides = ["r", "l"]
    elif args.grip == "auto":
        for o in bpy.data.objects:
            if o.type != "MESH":
                continue
            low = o.name.lower()
            if any(k in low for k in ("sword", "dagger", "hammer", "axe", "staff", "wand", "bow", "spear", "attached_")):
                hr_vg = o.vertex_groups.get("hand_r")
                hl_vg = o.vertex_groups.get("hand_l")
                if hl_vg and not hr_vg:
                    grip_sides.append("l")
                else:
                    grip_sides.append("r")
        grip_sides = sorted(set(grip_sides))

    # Auto-detect T-pose vs A-pose arm rest angle so native MPFB2 A-pose arms never clip into hips!
    ua_l = arm.data.bones.get("upperarm_l")
    arm_drop = 34.0
    if ua_l is not None:
        vec = (arm.matrix_world.to_3x3() @ (ua_l.tail_local - ua_l.head_local)).normalized()
        if vec.z < -0.35:
            arm_drop = 0.0  # already in natural A-pose!

    scene = bpy.context.scene
    scene.render.fps = args.fps
    arm.animation_data_clear()
    arm.animation_data_create()

    baked = []
    for clip in clip_list:
        n_frames = _CLIP_FRAMES.get(clip, 48)
        action = bpy.data.actions.new(name=clip)
        arm.animation_data.action = action
        used_bones: set[str] = set()
        # Sample cleanly every 2 frames + exact final loop frame
        frames = sorted(set(list(range(1, n_frames + 1, 2)) + [n_frames]))
        for f in frames:
            t = (f - 1) / max(1, n_frames - 1)
            spec, pdz = _eval_clip(clip, t, arm_drop=arm_drop)
            _pose_frame(arm, spec, pelvis_dz=pdz)
            bpy.context.view_layer.update()
            curled_bones = _apply_finger_grip_pose(arm, grip_sides) if grip_sides else []
            for bname in set(spec.keys()) | {"pelvis"} | set(curled_bones):
                pb = arm.pose.bones.get(bname)
                if pb is None:
                    continue
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
                if bname == "pelvis":
                    pb.keyframe_insert(data_path="location", frame=f)
                used_bones.add(bname)
        track = arm.animation_data.nla_tracks.new()
        track.name = clip
        strip = track.strips.new(clip, 1, action)
        strip.action_frame_start = 1
        strip.action_frame_end = n_frames
        arm.animation_data.action = None
        baked.append({"name": clip, "frames": n_frames, "bones": len(used_bones), "grip_sides": grip_sides})

    # Reset pose to rest before export
    _pose_frame(arm, {}, pelvis_dz=0.0)

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name != "Icosphere":
            o.select_set(True)
    bpy.context.view_layer.objects.active = arm

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_yup=True,
        export_materials="EXPORT",
    )
    print("RIG_ANIM_OK " + json.dumps({"ok": True, "out": str(out_p), "baked": baked}))


if __name__ == "__main__":
    _main()
