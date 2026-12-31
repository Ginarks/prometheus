"""Full-Power Zero-Browser Terminal 3D Character Studio (`gintools/term_studio.py`).

Two-zone interactive editor running straight inside Kitty (640-720px GPU EGL at **250+ FPS**
via in-place `f=24` raw RGB / `f=100` PNG!) or ANY terminal via truecolor ANSI half-blocks.

7 Interactive Tabs (`1`–`7`):
  - `[1] Body`    Height + ALL body morph sliders + Silhouette presets (`p`)
  - `[2] Face`    ALL facial morph sliders + Face presets (`f`) + Eye/Iris color
  - `[3] Look`    Skin Tone, Garment Tint, Hair Color/Gloss/Opacity, Shade Mode, Backdrop BG
  - `[4] Layers`  Toggle ANY mesh live (clothes, hair, beards, boots, gloves) + Outfit presets (`o`)
  - `[5] Hair`    Instant mutually-exclusive Hairstyle & Beard switcher + Hair presets
  - `[6] Anim`    Clip picker, Play/Pause, Speed, Scrubber, Turntable speed, Camera/Pitch/Zoom (`z`)
  - `[7] Preset`  Shared `data/studio_presets/` library (load/save/delete, PNG snapshot, QA, WebGL!)

Power Shortcuts:
  - `b` Big/Cinema Viewport toggle (~62% split <-> ~88% hero view!)
  - `d` Ghost `A | B` side-by-side live compare
  - `x` Randomize NPC (body, face, outfit, colors, hair, clip)
  - `e` 1-key in-house 4-panel `studio_inspect` QA check
  - `y` Save crisp PNG snapshot straight to `/tmp/term_snap_*.png`
  - `w` Save preset & hand off straight to WebGL Studio v5
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import select
import shutil
import subprocess
import sys
import termios
import time
import tty
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from gintools.character_qa import audit_character_glb
from gintools.cli_viewer import (
    GLBScene,
    _classify_slider_tab,
    _emit_ansi_halfblock,
    _emit_kitty_rgb,
    _kitty_delete_image,
    _slider_bar,
    _supports_kitty,
    load_glb_scene,
    render_frame as cpu_render_frame,
)
from gintools.gpu_renderer import try_create_gpu_renderer
from gintools.studio_inspect import _default_clean_prims, inspect_character_glb, render_preset_thumbnail

STUDIO_IMAGE_ID = 78

TABS: tuple[str, ...] = ("body", "face", "look", "layers", "hair", "anim", "presets")
SHADE_MODES: tuple[str, ...] = ("textured", "clay", "wire")
BACKDROPS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Slate", (15, 21, 30)),
    ("Void", (5, 7, 10)),
    ("Grey", (66, 72, 82)),
    ("Chroma", (16, 178, 86)),
    ("Sunset", (42, 24, 34)),
)
CAMERA_PRESETS: tuple[tuple[str, float, float, float], ...] = (
    ("Full", 18.0, 5.0, 1.06),
    ("3/4", 36.0, 7.0, 1.15),
    ("Torso", 14.0, 6.0, 1.65),
    ("Face", 10.0, 8.0, 2.40),
    ("Back", 180.0, 5.0, 1.06),
    ("Front", 0.0, 4.0, 1.06),
)
SKIN_SWATCHES: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Natural", "#ffffff", (1.0, 1.0, 1.0)),
    ("Porcelain", "#fff0ea", (1.0, 0.94, 0.92)),
    ("Peach", "#f5d0b5", (0.96, 0.82, 0.71)),
    ("WarmTan", "#d9a279", (0.85, 0.64, 0.47)),
    ("Bronze", "#b0744d", (0.69, 0.45, 0.30)),
    ("Espresso", "#6e4228", (0.43, 0.26, 0.16)),
    ("ElfPale", "#e6eef8", (0.90, 0.93, 0.97)),
    ("CyberBlue", "#9ad0ff", (0.60, 0.82, 1.0)),
)
PALETTE_SWATCHES: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Original", "#ffffff", (1.0, 1.0, 1.0)),
    ("Obsidian", "#334155", (0.45, 0.50, 0.56)),
    ("Crimson", "#ef4444", (1.0, 0.48, 0.48)),
    ("Sapphire", "#3b82f6", (0.55, 0.74, 1.0)),
    ("Emerald", "#10b981", (0.52, 0.96, 0.74)),
    ("Gold", "#f59e0b", (1.0, 0.84, 0.42)),
    ("Violet", "#8b5cf6", (0.72, 0.56, 1.0)),
    ("CyberPink", "#ec4899", (1.0, 0.56, 0.84)),
    ("Ivory", "#f8fafc", (1.0, 0.99, 0.96)),
    ("Olive", "#65a30d", (0.68, 0.86, 0.48)),
)
HAIR_COLORS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Natural", "#ffffff", (0.0, 0.0, 0.0)),
    ("Raven", "#18181b", (0.09, 0.09, 0.12)),
    ("Espresso", "#451a03", (0.28, 0.12, 0.06)),
    ("Auburn", "#9a3412", (0.62, 0.22, 0.08)),
    ("Honey", "#ca8a04", (0.80, 0.60, 0.22)),
    ("Platinum", "#e2e8f0", (0.86, 0.88, 0.92)),
    ("Rose", "#e11d74", (0.88, 0.18, 0.48)),
    ("CyberCyan", "#06b6d4", (0.10, 0.78, 0.88)),
    ("Violet", "#7c3aed", (0.52, 0.28, 0.88)),
    ("Silver", "#94a3b8", (0.62, 0.68, 0.76)),
)
EYE_COLORS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Natural", "#ffffff", (1.0, 1.0, 1.0)),
    ("Sapphire", "#3b82f6", (0.35, 0.60, 1.0)),
    ("Emerald", "#10b981", (0.25, 0.92, 0.58)),
    ("Amber", "#d97706", (0.98, 0.68, 0.20)),
    ("Violet", "#a855f7", (0.72, 0.42, 1.0)),
    ("Crimson", "#ef4444", (1.0, 0.28, 0.28)),
    ("Ice", "#cbd5e1", (0.82, 0.90, 1.0)),
)
SILHOUETTE_PRESETS: tuple[tuple[str, dict[str, float]], ...] = (
    ("Default", {}),
    ("Heroic", {"muscle": 0.75, "shoulders": 0.55, "hero_v_taper": 0.8, "chest_full": 0.35, "waist": -0.25}),
    ("Athletic", {"muscle": 0.55, "build": 0.25, "waist": -0.15, "hips": -0.05}),
    ("Curvy", {"bust_size": 0.55, "waist": -0.45, "hips": 0.55, "glutes": 0.6, "thighs": 0.35}),
    ("Hourglass", {"bust_size": 0.70, "waist": -0.65, "hips": 0.65, "glutes": 0.55, "hourglass": 0.7}),
    ("Heavy", {"weight": 0.65, "build": 0.55, "waist": 0.45, "hips": 0.35}),
    ("Slim", {"weight": -0.55, "build": -0.45, "muscle": -0.2, "waist": -0.35}),
)
FACE_PRESETS: tuple[tuple[str, dict[str, float]], ...] = (
    ("Default", {}),
    ("Sharp", {"jaw_width": 0.45, "chin_length": 0.25, "cheekbones": 0.65, "face_width": -0.25}),
    ("Soft", {"jaw_width": -0.35, "cheekbones": 0.20, "lip_fullness": 0.40, "eye_size": 0.35}),
    ("Heroic", {"jaw_width": 0.85, "chin_length": 0.65, "cheekbones": 0.80, "brow_ridge": 0.55}),
    ("Elf", {"cheekbones": 0.55, "chin_length": 0.35, "eye_size": 0.55, "jaw_width": -0.40}),
    ("Rugged", {"jaw_width": 0.65, "brow_ridge": 0.75, "nose_width": 0.45, "face_width": 0.35}),
)

_HAIR_RE = re.compile(r"(hair|waves|bob|braid|ponytail|mhair\d*)", re.I)
_BEARD_RE = re.compile(r"(beard|moust?ache|goatee|stache|facialhair)", re.I)
_BODY_RE = re.compile(r"^(body|base)$", re.I)
_EYE_RE = re.compile(r"^eyes?$", re.I)
_ALWAYS_KEEP_RE = re.compile(r"^(body|base|eyes?|eyebrows|eyelashes|mind_eyebrows|mind_eyelashes)", re.I)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _presets_dir() -> Path:
    p = (_repo_root() / "data" / "studio_presets").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class TermStudioState:
    """Mutable editor state backing the 2-zone big-viewport Terminal 3D Studio."""

    glb_path: Path
    scene: GLBScene
    gpu: Any = None
    backend: str = "CPU"
    audit: dict[str, Any] = field(default_factory=dict)
    all_prims: list[Any] = field(default_factory=list)
    hidden_prims: set[str] = field(default_factory=set)

    tab_idx: int = 0
    cursor: int = 0
    morph_values: dict[str, float] = field(default_factory=dict)
    height_val: float = 0.0
    preset_idx: int = 0
    face_preset_idx: int = 0
    outfit_idx: int = 0
    skin_idx: int = 0
    eye_idx: int = 0
    palette_idx: int = 0
    hair_col_idx: int = 0
    hair_gloss: float = 0.45
    hair_opacity: float = 1.0
    mode_idx: int = 0
    bg_idx: int = 0
    cam_idx: int = 0
    shader_idx: int = 0
    shader_clock: float = 0.0
    yaw_deg: float = 18.0
    pitch_deg: float = 5.0
    zoom: float = 1.06
    turntable: bool = True
    turntable_speed: float = 24.0
    big_view: bool = False
    clip_idx: int = 0
    anim_t: float = 0.0
    anim_speed: float = 1.0
    paused: bool = False
    compare_snap: dict[str, Any] | None = None
    compare_active: bool = False
    saved_presets: list[str] = field(default_factory=list)
    status_msg: str = "1-7 tabs · j/k move · h/l adjust · b big · d A/B · x rand · ? help"
    show_help: bool = False

    def __post_init__(self) -> None:
        if not self.all_prims:
            self.all_prims = list(self.scene.prims)
        self._orig_colors: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
            p.name: (p.base_color.copy(), p.tex_rgb.copy() if p.tex_rgb is not None else None)
            for p in self.all_prims
        }
        clean_set = {p.name for p in _default_clean_prims(self.all_prims)}
        if not self.hidden_prims:
            self.hidden_prims = {p.name for p in self.all_prims if p.name not in clean_set}
        self.body_keys = [k for k in self.scene.morph_names if _classify_slider_tab(k) != "face"]
        self.face_keys = [k for k in self.scene.morph_names if _classify_slider_tab(k) == "face"]
        self.hair_prims = [p.name for p in self.all_prims if _HAIR_RE.search(p.name)]
        self.beard_prims = [p.name for p in self.all_prims if _BEARD_RE.search(p.name)]
        self.is_male = any(p.name.lower() in ("boxers", "compressionsuit", "polo_t-shirt", "cargo_pants", "jacket_tie_pants") for p in self.all_prims)
        self.outfit_names = (
            ("Casual", "Rugged", "Suit", "Compression", "Boxers", "Naked", "All")
            if self.is_male
            else ("Bodysuit", "Dress", "Lingerie", "Naked", "All")
        )
        self.refresh_saved_presets()

    def refresh_saved_presets(self) -> None:
        self.saved_presets = sorted(p.stem for p in _presets_dir().glob("*.json"))

    def visible_prims(self) -> list[Any]:
        return [p for p in self.all_prims if p.name not in self.hidden_prims]

    def _apply_material_tints(self) -> None:
        """Apply live Skin Tone + Eye Iris tint directly to prim colors/textures."""
        skin_rgb = np.array(SKIN_SWATCHES[self.skin_idx][2], dtype=np.float32)
        eye_rgb = np.array(EYE_COLORS[self.eye_idx][2], dtype=np.float32)
        for p in self.all_prims:
            ob, ot = self._orig_colors[p.name]
            if _BODY_RE.match(p.name):
                p.base_color = np.clip(ob * skin_rgb, 0.0, 1.0)
                p.tex_rgb = np.clip(ot * skin_rgb[None, None, :], 0.0, 1.0) if ot is not None else None
            elif _EYE_RE.match(p.name):
                p.base_color = np.clip(ob * eye_rgb, 0.0, 1.0)
                p.tex_rgb = np.clip(ot * eye_rgb[None, None, :], 0.0, 1.0) if ot is not None else None
            else:
                p.base_color = ob.copy()
                p.tex_rgb = ot.copy() if ot is not None else None

    def rebuild_renderer(self, width: int, height: int) -> None:
        if self.gpu is not None:
            try:
                self.gpu.close()
            except Exception:
                pass
            self.gpu = None
        self._apply_material_tints()
        self.scene.prims = self.visible_prims() or list(self.all_prims)
        self.gpu = try_create_gpu_renderer(self.scene, width=width, height=height)
        self.backend = "GPU EGL" if self.gpu is not None else "CPU"

    def close(self) -> None:
        if self.gpu is not None:
            try:
                self.gpu.close()
            except Exception:
                pass
            self.gpu = None

    def apply_outfit(self, name: str, *, vp_w: int = 512, vp_h: int = 512) -> None:
        key = name.lower()
        cur_hair = next((h for h in self.hair_prims if h not in self.hidden_prims), self.hair_prims[0] if self.hair_prims else "")
        cur_beard = next((b for b in self.beard_prims if b not in self.hidden_prims), "")
        new_hidden: set[str] = set()
        for p in self.all_prims:
            pn = p.name
            nl = pn.lower()
            if _ALWAYS_KEEP_RE.search(nl):
                continue
            if _HAIR_RE.search(nl):
                if pn != cur_hair:
                    new_hidden.add(pn)
                continue
            if _BEARD_RE.search(nl):
                if not cur_beard or pn != cur_beard:
                    new_hidden.add(pn)
                continue
            if key == "all":
                continue
            if key == "naked":
                new_hidden.add(pn)
            elif key == "boxers":
                if "boxers" not in nl:
                    new_hidden.add(pn)
            elif key == "compression":
                if not any(k in nl for k in ("compression", "hero_boots", "heroboots", "gloves")):
                    new_hidden.add(pn)
            elif key == "casual":
                if not any(k in nl for k in ("polo", "cargo", "ankle", "socks")):
                    new_hidden.add(pn)
            elif key == "rugged":
                if not any(k in nl for k in ("sweater", "wool", "ankle", "socks", "gloves")):
                    new_hidden.add(pn)
            elif key == "suit":
                if not any(k in nl for k in ("jacket_tie", "suit", "ankle")):
                    new_hidden.add(pn)
            elif key == "bodysuit":
                if not any(k in nl for k in ("bodysuit", "heroine_suit", "heroboots", "heroine_boots", "gloves")):
                    new_hidden.add(pn)
            elif key == "dress":
                if not any(k in nl for k in ("dress", "ankle", "socks", "heels")):
                    new_hidden.add(pn)
            elif key == "lingerie":
                if not any(k in nl for k in ("bra", "brief", "garter", "stocking", "lingerie")):
                    new_hidden.add(pn)
        self.hidden_prims = new_hidden
        self.rebuild_renderer(vp_w, vp_h)
        self.status_msg = f"Outfit: {name} ({len(self.visible_prims())} meshes)"

    def set_hair(self, name: str, *, vp_w: int = 512, vp_h: int = 512) -> None:
        for h in self.hair_prims:
            if h == name:
                self.hidden_prims.discard(h)
            else:
                self.hidden_prims.add(h)
        self.rebuild_renderer(vp_w, vp_h)
        self.status_msg = f"Hair: {name}"

    def set_beard(self, name: str, *, vp_w: int = 512, vp_h: int = 512) -> None:
        for b in self.beard_prims:
            if name and b == name:
                self.hidden_prims.discard(b)
            else:
                self.hidden_prims.add(b)
        self.rebuild_renderer(vp_w, vp_h)
        self.status_msg = f"Beard: {name or 'None'}"

    def snapshot_look(self) -> dict[str, Any]:
        return {
            "morphs": dict(self.morph_values),
            "height": self.height_val,
            "palette_idx": self.palette_idx,
            "hair_col_idx": self.hair_col_idx,
            "hair_gloss": self.hair_gloss,
            "hair_opacity": self.hair_opacity,
            "mode_idx": self.mode_idx,
            "bg_idx": self.bg_idx,
            "clip_idx": self.clip_idx,
            "anim_t": self.anim_t,
        }

    def to_studio_preset_v2(self) -> dict[str, Any]:
        """Serialize into Preset JSON v2 (100% compatible with WebGL Studio v5!)."""
        body = {"height": round(self.height_val, 3)}
        face: dict[str, float] = {}
        for k, v in self.morph_values.items():
            if abs(v) < 1e-4:
                continue
            (face if k in self.face_keys else body)[k] = round(float(v), 3)
        return {
            "version": 2,
            "model": self.glb_path.name,
            "gender": "male" if self.is_male else "female",
            "skin_tint": SKIN_SWATCHES[self.skin_idx][1],
            "eye_color": EYE_COLORS[self.eye_idx][1] if self.eye_idx > 0 else "",
            "hair": next((h for h in self.hair_prims if h not in self.hidden_prims), ""),
            "beard": next((b for b in self.beard_prims if b not in self.hidden_prims), ""),
            "body": body,
            "face": face,
            "layer_vis": {p.name: (p.name not in self.hidden_prims) for p in self.all_prims},
            "palette": PALETTE_SWATCHES[self.palette_idx][0],
            "hair_color": HAIR_COLORS[self.hair_col_idx][1],
            "source": "term_studio",
        }

    def load_studio_preset_v2(self, data: dict[str, Any]) -> None:
        self.morph_values.clear()
        for sec in ("body", "face"):
            vals = data.get(sec)
            if isinstance(vals, dict):
                for k, v in vals.items():
                    if k == "height":
                        self.height_val = max(-1.0, min(1.0, float(v)))
                    elif k in self.scene.morph_names:
                        self.morph_values[k] = max(-1.0, min(1.0, float(v)))
        lvis = data.get("layer_vis")
        if isinstance(lvis, dict) and lvis:
            low = {str(k).lower(): bool(v) for k, v in lvis.items()}
            self.hidden_prims = {p.name for p in self.all_prims if not low.get(p.name.lower(), True)}
        skin_h = str(data.get("skin_tint", "")).lower()
        for i, (_n, hx, _rgb) in enumerate(SKIN_SWATCHES):
            if hx.lower() == skin_h:
                self.skin_idx = i
                break
        eye_h = str(data.get("eye_color", "")).lower()
        for i, (_n, hx, _rgb) in enumerate(EYE_COLORS):
            if eye_h and hx.lower() == eye_h:
                self.eye_idx = i
                break
        hcol = str(data.get("hair_color", "")).lower()
        for i, (_n, hx, _rgb) in enumerate(HAIR_COLORS):
            if hx.lower() == hcol:
                self.hair_col_idx = i
                break

    def _hair_params(self) -> dict[str, Any]:
        _nm, _hx, rgb = HAIR_COLORS[self.hair_col_idx]
        mix = 0.0 if self.hair_col_idx == 0 else 0.72
        return {
            "tint_mix": mix,
            "root_rgb": rgb,
            "tip_rgb": tuple(min(1.0, c * 1.25) for c in rgb),
            "gloss": self.hair_gloss,
            "opacity": self.hair_opacity,
        }

    def _render_single(self, width: int, height: int, snap: dict[str, Any] | None = None, *, label: str = "") -> np.ndarray:
        mv = snap["morphs"] if snap else self.morph_values
        hs = 1.0 + 0.1 * (snap["height"] if snap else self.height_val)
        p_idx = snap["palette_idx"] if snap else self.palette_idx
        m_idx = snap["mode_idx"] if snap else self.mode_idx
        b_idx = snap.get("bg_idx", self.bg_idx) if snap else self.bg_idx
        c_idx = snap["clip_idx"] if snap else self.clip_idx
        t_s = snap["anim_t"] if snap else self.anim_t
        pal_rgb = PALETTE_SWATCHES[p_idx][2]
        bg_rgb = BACKDROPS[b_idx][1]
        mode = SHADE_MODES[m_idx]
        if self.gpu is not None:
            from gintools.shaders import list_shaders

            sh_list = list_shaders()
            cur_sh = sh_list[self.shader_idx % len(sh_list)]
            rgb = self.gpu.render(
                width=width, height=height,
                yaw_deg=self.yaw_deg, pitch_deg=self.pitch_deg, zoom=self.zoom,
                clip_idx=c_idx, t_sec=t_s,
                morph_weights=mv, height_scale=hs,
                palette_rgb=pal_rgb, hair_params=self._hair_params(),
                mode=mode, bg_rgb=bg_rgb,
                shader=cur_sh, shader_time=self.shader_clock, audio_level=0.68,
            )
        else:
            rgb = cpu_render_frame(
                self.scene, width=width, height=height,
                yaw_deg=self.yaw_deg, pitch_deg=self.pitch_deg, zoom=self.zoom,
                clip_idx=c_idx, t_sec=t_s,
                morph_weights=mv, palette_rgb=pal_rgb, mode=mode, bg_rgb=bg_rgb,
            )
        if label:
            im = Image.fromarray(rgb)
            dr = ImageDraw.Draw(im)
            dr.rectangle((6, 6, 6 + len(label) * 7 + 12, 24), fill=(10, 15, 22))
            dr.text((12, 9), label, fill=(126, 240, 190))
            rgb = np.asarray(im, dtype=np.uint8)
        return rgb

    def render_viewport(self, width: int = 640, height: int = 640) -> np.ndarray:
        if self.compare_active and self.compare_snap is not None:
            hw = max(160, width // 2)
            left = self._render_single(hw, height, self.compare_snap, label="A: Saved")
            right = self._render_single(hw, height, None, label="B: Live")
            out = np.concatenate([left, right], axis=1)
            out[:, hw - 1 : hw + 1] = np.array([94, 234, 212], dtype=np.uint8)
            return out
        return self._render_single(width, height)

    def current_tab(self) -> str:
        return TABS[self.tab_idx]

    def _hair_rows(self) -> list[tuple[str, str]]:
        rows = [("hair", h) for h in self.hair_prims]
        if self.beard_prims:
            rows.append(("beard", ""))
            rows.extend(("beard", b) for b in self.beard_prims)
        return rows

    def tab_item_count(self) -> int:
        t = self.current_tab()
        if t == "body":
            return 1 + len(self.body_keys)
        if t == "face":
            return len(self.face_keys)
        if t == "look":
            return 8  # Garment, Skin, Eye, HairCol, Gloss, Opacity, Shade, Backdrop
        if t == "layers":
            return 1 + len(self.all_prims)  # Outfit preset row + every layer
        if t == "hair":
            return max(1, len(self._hair_rows()))
        if t == "anim":
            return 7  # Clip, Play/Pause, Speed, Scrubber, TurntableSpd, Pitch, Zoom
        return max(1, len(self.saved_presets))

    def adjust_selected(self, delta: float, *, vp_w: int = 640, vp_h: int = 640) -> None:
        t = self.current_tab()
        step = 1 if delta > 0 else -1
        if t == "body":
            if self.cursor == 0:
                self.height_val = round(max(-1.0, min(1.0, self.height_val + delta)), 3)
                self.status_msg = f"Height: {round(170 + 17 * self.height_val)} cm"
            elif self.body_keys:
                k = self.body_keys[min(self.cursor - 1, len(self.body_keys) - 1)]
                nv = round(max(-1.0, min(1.0, self.morph_values.get(k, 0.0) + delta)), 3)
                self.morph_values[k] = nv
                self.status_msg = f"{k}: {nv:+.2f}"
        elif t == "face" and self.face_keys:
            k = self.face_keys[min(self.cursor, len(self.face_keys) - 1)]
            nv = round(max(-1.0, min(1.0, self.morph_values.get(k, 0.0) + delta)), 3)
            self.morph_values[k] = nv
            self.status_msg = f"{k}: {nv:+.2f}"
        elif t == "look":
            if self.cursor == 0:
                self.palette_idx = (self.palette_idx + step) % len(PALETTE_SWATCHES)
                self.status_msg = f"Garment tint: {PALETTE_SWATCHES[self.palette_idx][0]}"
            elif self.cursor == 1:
                self.skin_idx = (self.skin_idx + step) % len(SKIN_SWATCHES)
                self.rebuild_renderer(vp_w, vp_h)
                self.status_msg = f"Skin tone: {SKIN_SWATCHES[self.skin_idx][0]}"
            elif self.cursor == 2:
                self.eye_idx = (self.eye_idx + step) % len(EYE_COLORS)
                self.rebuild_renderer(vp_w, vp_h)
                self.status_msg = f"Eye color: {EYE_COLORS[self.eye_idx][0]}"
            elif self.cursor == 3:
                self.hair_col_idx = (self.hair_col_idx + step) % len(HAIR_COLORS)
                self.status_msg = f"Hair color: {HAIR_COLORS[self.hair_col_idx][0]}"
            elif self.cursor == 4:
                self.hair_gloss = round(max(0.0, min(1.0, self.hair_gloss + delta)), 2)
                self.status_msg = f"Hair gloss: {int(self.hair_gloss * 100)}%"
            elif self.cursor == 5:
                self.hair_opacity = round(max(0.1, min(1.0, self.hair_opacity + delta)), 2)
                self.status_msg = f"Hair opacity: {int(self.hair_opacity * 100)}%"
            elif self.cursor == 6:
                self.mode_idx = (self.mode_idx + step) % len(SHADE_MODES)
                self.status_msg = f"Shading: {SHADE_MODES[self.mode_idx]}"
            else:
                self.bg_idx = (self.bg_idx + step) % len(BACKDROPS)
                self.status_msg = f"Backdrop: {BACKDROPS[self.bg_idx][0]}"
        elif t == "layers":
            if self.cursor == 0:
                self.outfit_idx = (self.outfit_idx + step) % len(self.outfit_names)
                self.apply_outfit(self.outfit_names[self.outfit_idx], vp_w=vp_w, vp_h=vp_h)
            else:
                nm = self.all_prims[min(self.cursor - 1, len(self.all_prims) - 1)].name
                if nm in self.hidden_prims:
                    self.hidden_prims.discard(nm)
                    self.status_msg = f"Shown: {nm}"
                else:
                    self.hidden_prims.add(nm)
                    self.status_msg = f"Hidden: {nm}"
                self.rebuild_renderer(vp_w, vp_h)
        elif t == "hair":
            hr = self._hair_rows()
            if hr:
                kind, nm = hr[min(self.cursor, len(hr) - 1)]
                if kind == "hair":
                    self.set_hair(nm, vp_w=vp_w, vp_h=vp_h)
                else:
                    self.set_beard(nm, vp_w=vp_w, vp_h=vp_h)
        elif t == "anim":
            if self.cursor == 0 and self.scene.clips:
                self.clip_idx = (self.clip_idx + step) % len(self.scene.clips)
                self.status_msg = f"Clip: {self.scene.clips[self.clip_idx].name}"
            elif self.cursor == 1:
                self.paused = not self.paused
                self.status_msg = "Paused" if self.paused else "Playing"
            elif self.cursor == 2:
                self.anim_speed = round(max(0.25, min(2.5, self.anim_speed + 0.25 * step)), 2)
                self.status_msg = f"Anim speed: {self.anim_speed:.2f}x"
            elif self.cursor == 3 and self.scene.clips:
                dur = max(0.05, self.scene.clips[self.clip_idx % len(self.scene.clips)].duration)
                self.paused = True
                self.anim_t = (self.anim_t + 0.05 * step * dur) % dur
                self.status_msg = f"Frame t={self.anim_t:.2f}s / {dur:.2f}s"
            elif self.cursor == 4:
                self.turntable_speed = round(max(0.0, min(90.0, self.turntable_speed + 6.0 * step)), 1)
                self.status_msg = f"Spin speed: {self.turntable_speed:.0f}°/s"
            elif self.cursor == 5:
                self.pitch_deg = round(max(-40.0, min(40.0, self.pitch_deg + 3.0 * step)), 1)
                self.status_msg = f"Pitch: {self.pitch_deg:+.0f}°"
            elif self.cursor == 6:
                self.zoom = round(max(0.65, min(3.0, self.zoom + 0.12 * step)), 2)
                self.status_msg = f"Zoom: {self.zoom:.2f}x"
        elif t == "presets" and self.saved_presets:
            nm = self.saved_presets[min(self.cursor, len(self.saved_presets) - 1)]
            jp = _presets_dir() / f"{nm}.json"
            if jp.is_file():
                self.load_studio_preset_v2(json.loads(jp.read_text(encoding="utf-8")))
                self.rebuild_renderer(vp_w, vp_h)
                self.status_msg = f"Loaded preset: {nm}"

    def cycle_silhouette(self) -> None:
        self.preset_idx = (self.preset_idx + 1) % len(SILHOUETTE_PRESETS)
        name, vals = SILHOUETTE_PRESETS[self.preset_idx]
        for k in list(self.morph_values):
            if k in self.body_keys:
                self.morph_values[k] = 0.0
        for k, v in vals.items():
            for bk in self.body_keys:
                if k in bk.lower():
                    self.morph_values[bk] = v
        self.status_msg = f"Silhouette: {name}"

    def cycle_face_preset(self) -> None:
        self.face_preset_idx = (self.face_preset_idx + 1) % len(FACE_PRESETS)
        name, vals = FACE_PRESETS[self.face_preset_idx]
        for k in list(self.morph_values):
            if k in self.face_keys:
                self.morph_values[k] = 0.0
        for k, v in vals.items():
            for fk in self.face_keys:
                if k in fk.lower():
                    self.morph_values[fk] = v
        self.status_msg = f"Face Preset: {name}"

    def randomize_look(self, rng: random.Random | None = None, *, vp_w: int = 640, vp_h: int = 640) -> None:
        r = rng or random.Random()
        self.morph_values.clear()
        for k in self.body_keys[:10]:
            self.morph_values[k] = round(r.uniform(-0.35, 0.55), 2)
        for k in self.face_keys[:6]:
            self.morph_values[k] = round(r.uniform(-0.4, 0.4), 2)
        self.height_val = round(r.uniform(-0.25, 0.35), 2)
        self.skin_idx = r.randrange(min(6, len(SKIN_SWATCHES)))
        self.eye_idx = r.randrange(len(EYE_COLORS))
        self.palette_idx = r.randrange(len(PALETTE_SWATCHES))
        self.hair_col_idx = r.randrange(len(HAIR_COLORS))
        if self.hair_prims:
            self.set_hair(r.choice(self.hair_prims), vp_w=vp_w, vp_h=vp_h)
        if self.scene.clips:
            self.clip_idx = r.randrange(len(self.scene.clips))
        self.status_msg = f"Randomized! ({PALETTE_SWATCHES[self.palette_idx][0]} · {HAIR_COLORS[self.hair_col_idx][0]} · {SKIN_SWATCHES[self.skin_idx][0]})"

    def save_preset(self, name: str | None = None) -> Path:
        nm = name or f"{self.glb_path.stem}_{int(time.time()) % 10000}"
        safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in nm).strip("_")[:48] or "term_preset"
        pd = _presets_dir()
        jp = pd / f"{safe}.json"
        tp = pd / f"{safe}.png"
        payload = self.to_studio_preset_v2()
        jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            render_preset_thumbnail(self.glb_path, tp, preset=payload, size=192, max_tex_dim=192)
        except Exception:
            pass
        self.refresh_saved_presets()
        self.status_msg = f"Saved: {safe} (shared w/ WebGL Studio v5!)"
        return jp

    def reset_selected(self) -> None:
        t = self.current_tab()
        if t == "body":
            if self.cursor == 0:
                self.height_val = 0.0
            elif self.body_keys:
                self.morph_values[self.body_keys[min(self.cursor - 1, len(self.body_keys) - 1)]] = 0.0
        elif t == "face" and self.face_keys:
            self.morph_values[self.face_keys[min(self.cursor, len(self.face_keys) - 1)]] = 0.0
        self.status_msg = "Reset to 0.00"


def build_panel_lines(st: TermStudioState, width: int = 44, max_rows: int = 28) -> list[str]:
    """Render compact ANSI control panel lines (pure function, easy to test)."""
    w = max(32, int(width))
    out: list[str] = []
    tab_hdr = []
    short = ("Bd", "Fc", "Lk", "Ly", "Hr", "An", "Pr")
    for i, lbl in enumerate(short):
        tag = f"{i + 1}:{lbl}"
        tab_hdr.append(f"\x1b[1;30;46m {tag} \x1b[0m" if i == st.tab_idx else f"\x1b[90m{tag}\x1b[0m")
    out.append(" ".join(tab_hdr))
    out.append("\x1b[36m" + "─" * min(w, 46) + "\x1b[0m")
    grade = str(st.audit.get("grade", "?"))
    gcol = "92" if grade == "PASS" else ("93" if grade == "WARN" else "91")
    cmp_tag = " \x1b[1;96m[A|B]\x1b[0m" if st.compare_active else ""
    out.append(f"\x1b[1m{st.glb_path.name[:18]}\x1b[0m \x1b[90m{st.backend}\x1b[0m \x1b[{gcol}m{grade}\x1b[0m{cmp_tag}")
    out.append("")

    if st.show_help:
        out.extend([
            "\x1b[1;96mTerminal Studio v2 Keybinds\x1b[0m",
            " 1-7   Tab (Body/Face/Look/Lay/Hair/An/Pre)",
            " j/k   Cursor  |  h/l  Adjust (±0.05/cycle)",
            " u/i   Fine nudge ±0.02 | 0  Reset slider",
            " b     BIG Cinema Viewport toggle!",
            " p/f/o Cycle Body / Face / Outfit preset",
            " d     Ghost A|B side-by-side compare",
            " x     Randomize NPC look (instant!)",
            " z     Camera zoom (Full..Front)",
            " m     Shading (textured/clay/wire)",
            " v     Turntable spin | Space Play/Pause",
            " c     Cycle GLSL shader (echo/wave/cel!)",
            " s     Save preset (shared w/ WebGL!)",
            " y     Save PNG snapshot -> /tmp/",
            " e     Run 4-panel in-house QA check",
            " w     Save & open WebGL Studio v5",
            " q/Esc Quit cleanly",
        ])
    else:
        t = st.current_tab()
        body_cap = max(8, max_rows - 7)
        if t == "body":
            rows = [("height", st.height_val)] + [(k, st.morph_values.get(k, 0.0)) for k in st.body_keys]
            vis_start = max(0, st.cursor - max(4, body_cap - 4))
            for idx in range(vis_start, min(len(rows), vis_start + body_cap)):
                k, v = rows[idx]
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {k[:14]:14s} {_slider_bar((v + 1.0) * 0.5, 11)} {v:+.2f}")
        elif t == "face":
            vis_start = max(0, st.cursor - max(4, body_cap - 4))
            for idx in range(vis_start, min(len(st.face_keys), vis_start + body_cap)):
                k = st.face_keys[idx]
                v = st.morph_values.get(k, 0.0)
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {k[:14]:14s} {_slider_bar((v + 1.0) * 0.5, 11)} {v:+.2f}")
        elif t == "look":
            items = [
                ("Garment Tint", PALETTE_SWATCHES[st.palette_idx][0]),
                ("Skin Tone", SKIN_SWATCHES[st.skin_idx][0]),
                ("Eye Color", EYE_COLORS[st.eye_idx][0]),
                ("Hair Color", HAIR_COLORS[st.hair_col_idx][0]),
                ("Hair Gloss", f"{_slider_bar(st.hair_gloss, 9)} {int(st.hair_gloss * 100)}%"),
                ("Hair Opacity", f"{_slider_bar(st.hair_opacity, 9)} {int(st.hair_opacity * 100)}%"),
                ("Shading", SHADE_MODES[st.mode_idx]),
                ("Backdrop BG", BACKDROPS[st.bg_idx][0]),
            ]
            for idx, (lbl, val) in enumerate(items):
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {lbl:13s} {val}")
        elif t == "layers":
            all_rows = [(f"Outfit: {st.outfit_names[st.outfit_idx]}", True)] + [
                (p.name, p.name not in st.hidden_prims) for p in st.all_prims
            ]
            vis_start = max(0, st.cursor - max(4, body_cap - 4))
            for idx in range(vis_start, min(len(all_rows), vis_start + body_cap)):
                nm, on = all_rows[idx]
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                mark = "\x1b[92m[✓]\x1b[0m" if on else "\x1b[90m[ ]\x1b[0m"
                out.append(f"{ptr} {nm[:26]:26s}" if idx == 0 else f"{ptr} {mark} {nm[:24]}")
        elif t == "hair":
            hr = st._hair_rows()
            vis_start = max(0, st.cursor - max(4, body_cap - 4))
            for idx in range(vis_start, min(len(hr), vis_start + body_cap)):
                kind, nm = hr[idx]
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                active = (nm in [x for x in (st.hair_prims if kind == "hair" else st.beard_prims) if x not in st.hidden_prims]) or (kind == "beard" and not nm and not any(b not in st.hidden_prims for b in st.beard_prims))
                mark = "\x1b[92m●\x1b[0m" if active else "\x1b[90m○\x1b[0m"
                lbl = f"Beard: None" if (kind == "beard" and not nm) else f"{'Hair' if kind=='hair' else 'Brd'}: {nm}"
                out.append(f"{ptr} {mark} {lbl[:28]}")
        elif t == "anim":
            c_name = st.scene.clips[st.clip_idx % len(st.scene.clips)].name if st.scene.clips else "Rest"
            dur = st.scene.clips[st.clip_idx % len(st.scene.clips)].duration if st.scene.clips else 1.0
            items = [
                ("Clip", c_name),
                ("Playback", "PAUSED" if st.paused else "PLAYING"),
                ("Anim Speed", f"{st.anim_speed:.2f}x"),
                ("Scrubber", f"{_slider_bar(st.anim_t / max(0.05, dur), 9)} {st.anim_t:.2f}s"),
                ("Spin Speed", f"{st.turntable_speed:.0f}°/s"),
                ("Pitch", f"{st.pitch_deg:+.0f}°"),
                ("Zoom", f"{st.zoom:.2f}x"),
            ]
            for idx, (lbl, val) in enumerate(items):
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {lbl:11s} {val}")
        elif t == "presets":
            if not st.saved_presets:
                out.append("  \x1b[90mNo presets saved — press s!\x1b[0m")
            else:
                for idx, nm in enumerate(st.saved_presets[:body_cap]):
                    ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                    out.append(f"{ptr} {nm[:26]} \x1b[90m(h/l)\x1b[0m")

    while len(out) < max(8, max_rows - 2):
        out.append("")
    out = out[: max(8, max_rows - 2)]
    out.append("\x1b[92m" + st.status_msg[:46] + "\x1b[0m")
    out.append("\x1b[90m1-7 tab · b big · d A/B · p/f/o · ? · q\x1b[0m")
    return out


def run_term_studio(
    glb_path: str | Path,
    *,
    preset_path: str | Path | None = None,
    size: int = 640,
    fps: float = 20.0,
    force_ansi: bool = False,
    raw_rgb: bool = True,
    max_frames: int = 0,
) -> int:
    """Launch the big-viewport 7-tab Terminal 3D Studio (Kitty GPU EGL ~250+ FPS or ANSI fallback)."""
    gp = Path(glb_path).expanduser().resolve()
    if not gp.is_file():
        raise FileNotFoundError(f"GLB not found: {gp}")
    scene = load_glb_scene(gp, max_tex_dim=384)
    st = TermStudioState(glb_path=gp, scene=scene)
    if preset_path:
        st.load_studio_preset_v2(json.loads(Path(preset_path).expanduser().read_text(encoding="utf-8")))
    st.audit = audit_character_glb(gp)
    st.rebuild_renderer(size, size)

    use_kitty = (not force_ansi) and _supports_kitty()
    is_tty = sys.stdin.isatty() and max_frames == 0
    old_tty = None
    dt_target = 1.0 / max(1.0, min(60.0, float(fps)))
    frames = 0

    try:
        if is_tty:
            old_tty = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            # Enter alternate screen buffer + hide cursor (keeps scrollback spotless, zero jitter!)
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
        last_t = time.perf_counter()
        last_panel_blob = ""
        last_frame_sig: tuple[Any, ...] | None = None
        while True:
            now = time.perf_counter()
            dt = max(0.001, min(0.2, now - last_t))
            last_t = now
            dirty = False
            if is_tty:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
                if rlist:
                    dirty = True
                    ch = sys.stdin.read(1)
                    if ch in ("q", "Q"):
                        break
                    if ch == "\x1b":
                        r2, _, _ = select.select([sys.stdin], [], [], 0.015)
                        if r2 and sys.stdin.read(1) == "[":
                            r3, _, _ = select.select([sys.stdin], [], [], 0.015)
                            code = sys.stdin.read(1) if r3 else ""
                            ch = {"A": "k", "B": "j", "C": "l", "D": "h"}.get(code, "")
                        elif st.show_help:
                            st.show_help = False
                            ch = ""
                        else:
                            break
                    if ch in ("1", "2", "3", "4", "5", "6", "7"):
                        st.tab_idx = int(ch) - 1
                        st.cursor = 0
                        st.show_help = False
                    elif ch in ("j", "J"):
                        st.cursor = (st.cursor + 1) % max(1, st.tab_item_count())
                    elif ch in ("k", "K"):
                        st.cursor = (st.cursor - 1) % max(1, st.tab_item_count())
                    elif ch in ("l", "L"):
                        st.adjust_selected(+0.05, vp_w=size, vp_h=size)
                    elif ch in ("h", "H"):
                        st.adjust_selected(-0.05, vp_w=size, vp_h=size)
                    elif ch == "i":
                        st.adjust_selected(+0.02, vp_w=size, vp_h=size)
                    elif ch == "u":
                        st.adjust_selected(-0.02, vp_w=size, vp_h=size)
                    elif ch == "0":
                        st.reset_selected()
                    elif ch == " ":
                        st.paused = not st.paused
                        st.status_msg = "Paused" if st.paused else "Playing"
                    elif ch in ("b", "B"):
                        st.big_view = not st.big_view
                        last_panel_blob = ""
                        sys.stdout.write("\x1b[2J")
                        st.status_msg = f"Big Cinema View: {'ON' if st.big_view else 'OFF'}"
                    elif ch in ("v", "V"):
                        st.turntable = not st.turntable
                        st.status_msg = f"Turntable: {'ON' if st.turntable else 'OFF'}"
                    elif ch in ("m", "M"):
                        st.mode_idx = (st.mode_idx + 1) % len(SHADE_MODES)
                        st.status_msg = f"Shading: {SHADE_MODES[st.mode_idx]}"
                    elif ch in ("p", "P"):
                        st.cycle_silhouette()
                    elif ch in ("f", "F"):
                        st.cycle_face_preset()
                    elif ch in ("o", "O"):
                        st.outfit_idx = (st.outfit_idx + 1) % len(st.outfit_names)
                        st.apply_outfit(st.outfit_names[st.outfit_idx], vp_w=size, vp_h=size)
                    elif ch in ("x", "X"):
                        st.randomize_look(vp_w=size, vp_h=size)
                    elif ch in ("c", "C"):
                        from gintools.shaders import list_shaders

                        sh_list = list_shaders()
                        st.shader_idx = (st.shader_idx + 1) % len(sh_list)
                        st.status_msg = f"Shader: {sh_list[st.shader_idx]}"
                    elif ch in ("z", "Z"):
                        st.cam_idx = (st.cam_idx + 1) % len(CAMERA_PRESETS)
                        cn, cy, cp, cz = CAMERA_PRESETS[st.cam_idx]
                        st.yaw_deg, st.pitch_deg, st.zoom = cy, cp, cz
                        st.status_msg = f"Camera: {cn}"
                    elif ch in ("d", "D"):
                        if st.compare_snap is None or not st.compare_active:
                            st.compare_snap = copy.deepcopy(st.snapshot_look())
                            st.compare_active = True
                            st.status_msg = "Ghost A saved! Tweak to compare A|B (d=off)"
                        else:
                            st.compare_active = False
                            st.status_msg = "Compare OFF"
                    elif ch in ("s", "S"):
                        st.save_preset()
                    elif ch in ("y", "Y"):
                        snap_p = Path(f"/tmp/term_snap_{gp.stem}_{int(time.time()) % 10000}.png")
                        Image.fromarray(st.render_viewport(width=size, height=size)).save(snap_p)
                        st.status_msg = f"Saved snapshot -> {snap_p.name}"
                    elif ch in ("e", "E"):
                        out_sh = Path(f"/tmp/term_qa_{gp.stem}.jpg")
                        rep = inspect_character_glb(gp, out_sh, preset=st.to_studio_preset_v2(), clip_name="walk")
                        st.status_msg = f"QA: {rep['audit'].get('grade')} ({rep['elapsed_ms']}ms) -> {out_sh.name}"
                    elif ch in ("w", "W"):
                        jp = st.save_preset()
                        subprocess.Popen(
                            [sys.executable, "-m", "gintools.web_studio", str(gp)],
                            cwd=str(_repo_root()),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True,
                        )
                        st.status_msg = f"Saved {jp.stem} & launched WebGL Studio v5!"
                    elif ch == "?":
                        st.show_help = not st.show_help
            if st.turntable and not st.paused:
                st.yaw_deg = (st.yaw_deg + st.turntable_speed * dt) % 360.0
            from gintools.shaders import list_shaders

            sh_list = list_shaders()
            cur_sh = sh_list[st.shader_idx % len(sh_list)]
            if not st.paused and st.scene.clips:
                dur = max(0.05, st.scene.clips[st.clip_idx % len(st.scene.clips)].duration)
                st.anim_t = (st.anim_t + dt * st.anim_speed) % dur
            if cur_sh in ("wave", "echo", "cyber", "crt", "noir"):
                st.shader_clock += dt

            term_sz = shutil.get_terminal_size((120, 34))
            if st.big_view:
                vp_cols = max(48, term_sz.columns - 2)
                vp_rows = max(18, term_sz.lines - 2)
            else:
                vp_cols = max(42, min(int(term_sz.columns * 0.62), term_sz.columns - 38))
                vp_rows = max(18, term_sz.lines - 2)
            panel_col = vp_cols + 3
            panel_w = max(32, term_sz.columns - panel_col)

            # Skip redundant redraws completely when paused & unchanged (zero idle flicker/CPU!)
            anim_sh = round(st.shader_clock, 2) if cur_sh in ("wave", "echo", "cyber", "crt", "noir") else 0.0
            frame_sig = (
                round(st.yaw_deg, 2), round(st.pitch_deg, 2), round(st.zoom, 3),
                st.clip_idx, round(st.anim_t, 3), st.mode_idx, st.bg_idx,
                st.shader_idx, anim_sh,
                st.palette_idx, st.skin_idx, st.eye_idx, st.hair_col_idx,
                st.big_view, st.compare_active, st.tab_idx, st.cursor,
                st.show_help, term_sz.columns, term_sz.lines, dirty,
            )
            if is_tty and not dirty and frame_sig == last_frame_sig:
                time.sleep(0.03)
                continue
            last_frame_sig = frame_sig

            rgb = st.render_viewport(width=size, height=size)
            if use_kitty:
                seq = _emit_kitty_rgb(
                    rgb,
                    image_id=STUDIO_IMAGE_ID,
                    placement_id=1,
                    cols=vp_cols,
                    rows=vp_rows,
                    pos=(1, 1),
                    no_cursor_move=True,
                    raw_rgb=raw_rgb,
                )
            else:
                seq = _emit_ansi_halfblock(rgb, cols=min(72, vp_cols), pos=(1, 1))

            panel_seq = ""
            if is_tty:
                if st.big_view:
                    cur_panel = f"\x1b[{term_sz.lines};1H\x1b[2K\x1b[92m{st.status_msg[:72]}\x1b[0m  \x1b[90m[b exit big · p/f/o · d A/B · x rand · q]\x1b[0m"
                else:
                    lines = build_panel_lines(st, width=panel_w, max_rows=vp_rows)
                    cur_panel = "".join(f"\x1b[{ri + 1};{panel_col}H\x1b[K{ln}" for ri, ln in enumerate(lines))
                if cur_panel != last_panel_blob:
                    panel_seq = cur_panel
                    last_panel_blob = cur_panel

            # Synchronized Output (DECSET 2026): Kitty/Ghostty/WezTerm swap frame + panel atomically in 1 VSync!
            if is_tty:
                sys.stdout.write("\x1b[?2026h" + seq + panel_seq + "\x1b[?2026l")
            else:
                sys.stdout.write(seq)
            sys.stdout.flush()
            frames += 1
            if max_frames > 0 and frames >= max_frames:
                break
            rem = dt_target - (time.perf_counter() - now)
            if rem > 0.002:
                time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        st.close()
        if old_tty is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_tty)
        if use_kitty and is_tty:
            sys.stdout.write(_kitty_delete_image(STUDIO_IMAGE_ID))
        if is_tty:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Big-viewport 7-tab Terminal 3D Character Studio (Kitty GPU EGL ~250+ FPS / ANSI).")
    ap.add_argument("glb", help="Path to character .glb file")
    ap.add_argument("--preset", default="", help="Optional Studio Preset JSON v2 to load")
    ap.add_argument("--size", type=int, default=640, help="GPU render size in px (default: 640)")
    ap.add_argument("--fps", type=float, default=20.0, help="Target FPS (default: 20)")
    ap.add_argument("--ansi", action="store_true", help="Force ANSI half-block fallback")
    ap.add_argument("--png", action="store_true", help="Use PNG f=100 instead of raw f=24 Kitty frames (good over SSH)")
    ap.add_argument("--frames", type=int, default=0, help="Render N frames and exit (test/bench)")
    args = ap.parse_args(argv)
    return run_term_studio(
        args.glb,
        preset_path=args.preset or None,
        size=args.size,
        fps=args.fps,
        force_ansi=args.ansi,
        raw_rgb=not args.png,
        max_frames=args.frames,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
