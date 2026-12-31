"""Full Terminal 3D Character Studio (`gintools/term_studio.py`).

Two-zone interactive editor running straight inside Kitty (in-place `f=24`/`f=100` GPU EGL
at ~2.5 ms/frame!) or ANY terminal via truecolor ANSI half-blocks — ZERO browser, ZERO Blender!

Creative terminal workarounds built right in:
  - `[1] Body`   live morph sliders + 1-key Silhouette Presets (`p`)
  - `[2] Face`   live facial morph sliders (`jaw_width`, `chin_length`, `cheekbones`, ...)
  - `[3] Look`   hair ombre tint/gloss/opacity, garment palette tint, layer visibility & shading mode
  - `[4] Anim`   clip picker, play/pause, speed, frame scrubber & camera focus presets (`z`)
  - `[5] Preset` shared `data/studio_presets/` library (100% compatible with WebGL Studio v5!)
  - `d`          **Ghost A/B Compare** — snapshot current look, tweak live, see `A | B` side-by-side!
  - `x`          **Randomize Look** — instant NPC variations for game prototyping!
  - `e`          **1-Key In-House QA Check** — 4-panel `studio_inspect` turnaround + PASS/WARN/FAIL
  - `w`          **Handoff to WebGL Studio v5** — saves preset & opens browser editor on demand!
"""
from __future__ import annotations

import argparse
import copy
import json
import random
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

TABS: tuple[str, ...] = ("body", "face", "look", "anim", "presets")
SHADE_MODES: tuple[str, ...] = ("textured", "clay", "wire")
CAMERA_PRESETS: tuple[tuple[str, float, float, float], ...] = (
    ("Full", 18.0, 5.0, 1.08),
    ("3/4", 36.0, 7.0, 1.16),
    ("Face", 10.0, 8.0, 2.35),
    ("Back", 180.0, 5.0, 1.08),
    ("Front", 0.0, 4.0, 1.08),
)
PALETTE_SWATCHES: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Original", "#ffffff", (1.0, 1.0, 1.0)),
    ("Crimson", "#ef4444", (1.0, 0.52, 0.52)),
    ("Sapphire", "#3b82f6", (0.58, 0.76, 1.0)),
    ("Emerald", "#10b981", (0.55, 0.96, 0.76)),
    ("Gold", "#f59e0b", (1.0, 0.85, 0.45)),
    ("CyberPink", "#ec4899", (1.0, 0.58, 0.84)),
    ("Arctic", "#94a3b8", (0.76, 0.84, 0.94)),
    ("Obsidian", "#334155", (0.48, 0.52, 0.58)),
)
HAIR_COLORS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("Natural", "#ffffff", (0.0, 0.0, 0.0)),
    ("Raven", "#18181b", (0.10, 0.10, 0.13)),
    ("Auburn", "#9a3412", (0.60, 0.20, 0.08)),
    ("Honey", "#ca8a04", (0.78, 0.58, 0.22)),
    ("Platinum", "#e2e8f0", (0.86, 0.88, 0.92)),
    ("Rose", "#e11d74", (0.88, 0.18, 0.48)),
    ("CyberCyan", "#06b6d4", (0.10, 0.78, 0.88)),
    ("Violet", "#7c3aed", (0.52, 0.28, 0.88)),
)
SILHOUETTE_PRESETS: tuple[tuple[str, dict[str, float]], ...] = (
    ("Default", {}),
    ("Heroic", {"muscle": 0.75, "shoulders": 0.55, "hero_v_taper": 0.8, "chest_full": 0.35, "waist": -0.25}),
    ("Athletic", {"muscle": 0.55, "build": 0.25, "waist": -0.15, "hips": -0.05}),
    ("Curvy", {"bust_size": 0.55, "waist": -0.45, "hips": 0.55, "glutes": 0.6, "thighs": 0.35}),
    ("Heavy", {"weight": 0.65, "build": 0.55, "waist": 0.45, "hips": 0.35}),
    ("Slim", {"weight": -0.55, "build": -0.45, "muscle": -0.2, "waist": -0.35}),
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _presets_dir() -> Path:
    p = (_repo_root() / "data" / "studio_presets").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class TermStudioState:
    """Mutable editor state backing the 2-zone Terminal 3D Studio."""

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
    palette_idx: int = 0
    hair_col_idx: int = 0
    hair_gloss: float = 0.45
    hair_opacity: float = 1.0
    mode_idx: int = 0
    cam_idx: int = 0
    yaw_deg: float = 18.0
    pitch_deg: float = 5.0
    zoom: float = 1.08
    turntable: bool = True
    clip_idx: int = 0
    anim_t: float = 0.0
    anim_speed: float = 1.0
    paused: bool = False
    compare_snap: dict[str, Any] | None = None
    compare_active: bool = False
    saved_presets: list[str] = field(default_factory=list)
    status_msg: str = "Ready — 1-5 tabs · j/k move · h/l adjust · d compare · x random · ? keys"
    show_help: bool = False

    def __post_init__(self) -> None:
        if not self.all_prims:
            self.all_prims = list(self.scene.prims)
        clean_set = {p.name for p in _default_clean_prims(self.all_prims)}
        if not self.hidden_prims:
            self.hidden_prims = {p.name for p in self.all_prims if p.name not in clean_set}
        self.body_keys = [k for k in self.scene.morph_names if _classify_slider_tab(k) != "face"]
        self.face_keys = [k for k in self.scene.morph_names if _classify_slider_tab(k) == "face"]
        self.refresh_saved_presets()

    def refresh_saved_presets(self) -> None:
        pd = _presets_dir()
        self.saved_presets = sorted(p.stem for p in pd.glob("*.json"))

    def visible_prims(self) -> list[Any]:
        return [p for p in self.all_prims if p.name not in self.hidden_prims]

    def rebuild_renderer(self, width: int, height: int) -> None:
        if self.gpu is not None:
            try:
                self.gpu.close()
            except Exception:
                pass
            self.gpu = None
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

    def snapshot_look(self) -> dict[str, Any]:
        return {
            "morphs": dict(self.morph_values),
            "height": self.height_val,
            "palette_idx": self.palette_idx,
            "hair_col_idx": self.hair_col_idx,
            "hair_gloss": self.hair_gloss,
            "hair_opacity": self.hair_opacity,
            "mode_idx": self.mode_idx,
            "clip_idx": self.clip_idx,
            "anim_t": self.anim_t,
        }

    def to_studio_preset_v2(self) -> dict[str, Any]:
        """Serialize current Terminal Studio state into the exact Preset JSON v2 shared with WebGL Studio v5."""
        body = {"height": round(self.height_val, 3)}
        face: dict[str, float] = {}
        for k, v in self.morph_values.items():
            if abs(v) < 1e-4:
                continue
            if k in self.face_keys:
                face[k] = round(float(v), 3)
            else:
                body[k] = round(float(v), 3)
        layer_vis = {p.name: (p.name not in self.hidden_prims) for p in self.all_prims}
        return {
            "version": 2,
            "model": self.glb_path.name,
            "gender": "male" if any(p.name.lower() in ("boxers", "compressionsuit", "polo_t-shirt") for p in self.all_prims) else "female",
            "skin_tint": "#ffffff",
            "body": body,
            "face": face,
            "layer_vis": layer_vis,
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
        c_idx = snap["clip_idx"] if snap else self.clip_idx
        t_s = snap["anim_t"] if snap else self.anim_t
        pal_rgb = PALETTE_SWATCHES[p_idx][2]
        mode = SHADE_MODES[m_idx]
        if self.gpu is not None:
            rgb = self.gpu.render(
                width=width, height=height,
                yaw_deg=self.yaw_deg, pitch_deg=self.pitch_deg, zoom=self.zoom,
                clip_idx=c_idx, t_sec=t_s,
                morph_weights=mv, height_scale=hs,
                palette_rgb=pal_rgb, hair_params=self._hair_params(),
                mode=mode, bg_rgb=(15, 21, 30),
            )
        else:
            rgb = cpu_render_frame(
                self.scene, width=width, height=height,
                yaw_deg=self.yaw_deg, pitch_deg=self.pitch_deg, zoom=self.zoom,
                clip_idx=c_idx, t_sec=t_s,
                morph_weights=mv, palette_rgb=pal_rgb, mode=mode, bg_rgb=(15, 21, 30),
            )
        if label:
            im = Image.fromarray(rgb)
            dr = ImageDraw.Draw(im)
            dr.rectangle((4, 4, 4 + len(label) * 7 + 12, 22), fill=(10, 15, 22))
            dr.text((10, 7), label, fill=(126, 240, 190))
            rgb = np.asarray(im, dtype=np.uint8)
        return rgb

    def render_viewport(self, width: int = 384, height: int = 384) -> np.ndarray:
        """Render live viewport (or side-by-side Ghost A/B Compare when `compare_active` is True)."""
        if self.compare_active and self.compare_snap is not None:
            hw = max(128, width // 2)
            left = self._render_single(hw, height, self.compare_snap, label="A: Saved")
            right = self._render_single(hw, height, None, label="B: Live")
            out = np.concatenate([left, right], axis=1)
            out[:, hw - 1 : hw + 1] = np.array([94, 234, 212], dtype=np.uint8)
            return out
        return self._render_single(width, height)

    def current_tab(self) -> str:
        return TABS[self.tab_idx]

    def tab_item_count(self) -> int:
        t = self.current_tab()
        if t == "body":
            return 1 + len(self.body_keys)  # height + body morphs
        if t == "face":
            return len(self.face_keys)
        if t == "look":
            return 5  # Palette, Hair Color, Hair Gloss, Hair Opacity, Shade Mode
        if t == "anim":
            return 4  # Clip, Play/Pause, Speed, Scrubber
        return max(1, len(self.saved_presets))

    def adjust_selected(self, delta: float, *, vp_w: int = 384, vp_h: int = 384) -> None:
        t = self.current_tab()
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
            step = 1 if delta > 0 else -1
            if self.cursor == 0:
                self.palette_idx = (self.palette_idx + step) % len(PALETTE_SWATCHES)
                self.status_msg = f"Garment tint: {PALETTE_SWATCHES[self.palette_idx][0]}"
            elif self.cursor == 1:
                self.hair_col_idx = (self.hair_col_idx + step) % len(HAIR_COLORS)
                self.status_msg = f"Hair color: {HAIR_COLORS[self.hair_col_idx][0]}"
            elif self.cursor == 2:
                self.hair_gloss = round(max(0.0, min(1.0, self.hair_gloss + delta)), 2)
                self.status_msg = f"Hair gloss: {int(self.hair_gloss * 100)}%"
            elif self.cursor == 3:
                self.hair_opacity = round(max(0.1, min(1.0, self.hair_opacity + delta)), 2)
                self.status_msg = f"Hair opacity: {int(self.hair_opacity * 100)}%"
            else:
                self.mode_idx = (self.mode_idx + step) % len(SHADE_MODES)
                self.status_msg = f"Shading: {SHADE_MODES[self.mode_idx]}"
        elif t == "anim":
            step = 1 if delta > 0 else -1
            if self.cursor == 0 and self.scene.clips:
                self.clip_idx = (self.clip_idx + step) % len(self.scene.clips)
                self.status_msg = f"Clip: {self.scene.clips[self.clip_idx].name}"
            elif self.cursor == 1:
                self.paused = not self.paused
                self.status_msg = "Paused" if self.paused else "Playing"
            elif self.cursor == 2:
                self.anim_speed = round(max(0.25, min(2.5, self.anim_speed + (0.25 if delta > 0 else -0.25))), 2)
                self.status_msg = f"Speed: {self.anim_speed:.2f}x"
            elif self.cursor == 3 and self.scene.clips:
                dur = max(0.05, self.scene.clips[self.clip_idx % len(self.scene.clips)].duration)
                self.paused = True
                self.anim_t = (self.anim_t + (0.06 if delta > 0 else -0.06) * dur) % dur
                self.status_msg = f"Frame t={self.anim_t:.2f}s / {dur:.2f}s"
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

    def randomize_look(self, rng: random.Random | None = None) -> None:
        r = rng or random.Random()
        self.morph_values.clear()
        for k in self.body_keys[:8]:
            self.morph_values[k] = round(r.uniform(-0.35, 0.55), 2)
        for k in self.face_keys[:6]:
            self.morph_values[k] = round(r.uniform(-0.4, 0.4), 2)
        self.height_val = round(r.uniform(-0.3, 0.4), 2)
        self.palette_idx = r.randrange(len(PALETTE_SWATCHES))
        self.hair_col_idx = r.randrange(len(HAIR_COLORS))
        if self.scene.clips:
            self.clip_idx = r.randrange(len(self.scene.clips))
        self.status_msg = f"Randomized NPC! ({PALETTE_SWATCHES[self.palette_idx][0]} / {HAIR_COLORS[self.hair_col_idx][0]})"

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
        self.status_msg = f"Saved preset: {safe} (shared w/ WebGL Studio v5!)"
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
        self.status_msg = "Reset slider to 0.00"


def build_panel_lines(st: TermStudioState, width: int = 44, max_rows: int = 24) -> list[str]:
    """Render clean ANSI right-side control panel lines (pure function, easy to unit-test!)."""
    w = max(30, int(width))
    out: list[str] = []
    tab_hdr = []
    for i, nm in enumerate(TABS):
        lbl = f"[{i + 1}]{nm.title()[:5]}"
        if i == st.tab_idx:
            tab_hdr.append(f"\x1b[1;30;46m {lbl} \x1b[0m")
        else:
            tab_hdr.append(f"\x1b[90m{lbl}\x1b[0m")
    out.append(" ".join(tab_hdr))
    out.append("\x1b[36m" + "─" * min(w, 46) + "\x1b[0m")
    grade = str(st.audit.get("grade", "?"))
    gcol = "92" if grade == "PASS" else ("93" if grade == "WARN" else "91")
    cmp_tag = " \x1b[1;96m[A|B]\x1b[0m" if st.compare_active else ""
    out.append(f"\x1b[1m{st.glb_path.name[:20]}\x1b[0m \x1b[90m({st.backend})\x1b[0m \x1b[{gcol}m{grade}\x1b[0m{cmp_tag}")
    out.append("")

    if st.show_help:
        out.extend([
            "\x1b[1;96mTerminal Studio Keybinds\x1b[0m",
            " 1-5   Switch tab (Body/Face/Look/Anim/Pre)",
            " j/k   Move cursor  |  h/l  Adjust ±0.05",
            " u/i   Fine nudge ±0.02 | 0  Reset slider",
            " p     Cycle Silhouette preset",
            " d     Toggle Ghost A/B compare view",
            " x     Randomize NPC look (instant!)",
            " z     Camera zoom (Full/3-4/Face/Back/Fr)",
            " m     Shading (textured/clay/wire)",
            " v     Toggle turntable spin",
            " Space Play/Pause animation",
            " s     Save preset (shared w/ WebGL!)",
            " e     Run 4-panel in-house QA check",
            " w     Save & open in WebGL Studio v5",
            " q/Esc Quit cleanly",
        ])
    else:
        t = st.current_tab()
        if t == "body":
            rows = [("height", st.height_val)] + [(k, st.morph_values.get(k, 0.0)) for k in st.body_keys]
            vis_start = max(0, st.cursor - max(4, max_rows - 10))
            for idx in range(vis_start, min(len(rows), vis_start + max(6, max_rows - 8))):
                k, v = rows[idx]
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                bar = _slider_bar((v + 1.0) * 0.5, width=12)
                lbl = f"{k[:14]:14s}"
                out.append(f"{ptr} {lbl} {bar} {v:+.2f}")
        elif t == "face":
            vis_start = max(0, st.cursor - max(4, max_rows - 10))
            for idx in range(vis_start, min(len(st.face_keys), vis_start + max(6, max_rows - 8))):
                k = st.face_keys[idx]
                v = st.morph_values.get(k, 0.0)
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                bar = _slider_bar((v + 1.0) * 0.5, width=12)
                out.append(f"{ptr} {k[:14]:14s} {bar} {v:+.2f}")
        elif t == "look":
            items = [
                ("Garment Tint", PALETTE_SWATCHES[st.palette_idx][0]),
                ("Hair Color", HAIR_COLORS[st.hair_col_idx][0]),
                ("Hair Gloss", f"{_slider_bar(st.hair_gloss, 10)} {int(st.hair_gloss * 100)}%"),
                ("Hair Opacity", f"{_slider_bar(st.hair_opacity, 10)} {int(st.hair_opacity * 100)}%"),
                ("Shading Mode", SHADE_MODES[st.mode_idx]),
            ]
            for idx, (lbl, val) in enumerate(items):
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {lbl:13s} {val}")
        elif t == "anim":
            c_name = st.scene.clips[st.clip_idx % len(st.scene.clips)].name if st.scene.clips else "Rest"
            dur = st.scene.clips[st.clip_idx % len(st.scene.clips)].duration if st.scene.clips else 1.0
            items = [
                ("Clip", c_name),
                ("Playback", "PAUSED" if st.paused else "PLAYING"),
                ("Speed", f"{st.anim_speed:.2f}x"),
                ("Scrubber", f"{_slider_bar(st.anim_t / max(0.05, dur), 10)} {st.anim_t:.2f}s"),
            ]
            for idx, (lbl, val) in enumerate(items):
                ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                out.append(f"{ptr} {lbl:11s} {val}")
        elif t == "presets":
            if not st.saved_presets:
                out.append("  \x1b[90mNo presets saved yet — press s!\x1b[0m")
            else:
                for idx, nm in enumerate(st.saved_presets[: max(6, max_rows - 8)]):
                    ptr = "\x1b[1;96m▸\x1b[0m" if idx == st.cursor else " "
                    out.append(f"{ptr} {nm[:28]}  \x1b[90m(h/l load)\x1b[0m")

    while len(out) < max(8, max_rows - 2):
        out.append("")
    out = out[: max(8, max_rows - 2)]
    out.append("\x1b[92m" + st.status_msg[:46] + "\x1b[0m")
    out.append("\x1b[90m1-5 tab · d A/B · x rand · s save · ? help · q\x1b[0m")
    return out


def run_term_studio(
    glb_path: str | Path,
    *,
    preset_path: str | Path | None = None,
    size: int = 384,
    fps: float = 15.0,
    force_ansi: bool = False,
    raw_rgb: bool = True,
    max_frames: int = 0,
) -> int:
    """Launch the interactive 2-zone Terminal 3D Studio (Kitty GPU EGL or ANSI fallback)."""
    gp = Path(glb_path).expanduser().resolve()
    if not gp.is_file():
        raise FileNotFoundError(f"GLB not found: {gp}")
    scene = load_glb_scene(gp, max_tex_dim=256)
    st = TermStudioState(glb_path=gp, scene=scene)
    if preset_path:
        st.load_studio_preset_v2(json.loads(Path(preset_path).expanduser().read_text(encoding="utf-8")))
    st.audit = audit_character_glb(gp)
    st.rebuild_renderer(size, size)

    use_kitty = (not force_ansi) and _supports_kitty()
    is_tty = sys.stdin.isatty() and max_frames == 0
    old_tty = None
    dt_target = 1.0 / max(1.0, min(30.0, float(fps)))
    frames = 0

    try:
        if is_tty:
            old_tty = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            sys.stdout.write("\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
        last_t = time.perf_counter()
        while True:
            now = time.perf_counter()
            dt = max(0.001, min(0.2, now - last_t))
            last_t = now
            if is_tty:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch in ("q", "Q"):
                        break
                    if ch == "\x1b":
                        # Distinguish bare Esc vs arrow escape sequences (\x1b[A/B/C/D)
                        r2, _, _ = select.select([sys.stdin], [], [], 0.015)
                        if r2 and sys.stdin.read(1) == "[":
                            r3, _, _ = select.select([sys.stdin], [], [], 0.015)
                            code = sys.stdin.read(1) if r3 else ""
                            if code == "A":
                                ch = "k"
                            elif code == "B":
                                ch = "j"
                            elif code == "C":
                                ch = "l"
                            elif code == "D":
                                ch = "h"
                            else:
                                ch = ""
                        elif st.show_help:
                            st.show_help = False
                            ch = ""
                        else:
                            break
                    if ch in ("1", "2", "3", "4", "5"):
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
                    elif ch in ("v", "V"):
                        st.turntable = not st.turntable
                        st.status_msg = f"Turntable: {'ON' if st.turntable else 'OFF'}"
                    elif ch in ("m", "M"):
                        st.mode_idx = (st.mode_idx + 1) % len(SHADE_MODES)
                        st.status_msg = f"Shading: {SHADE_MODES[st.mode_idx]}"
                    elif ch in ("p", "P"):
                        st.cycle_silhouette()
                    elif ch in ("x", "X"):
                        st.randomize_look()
                    elif ch in ("z", "Z"):
                        st.cam_idx = (st.cam_idx + 1) % len(CAMERA_PRESETS)
                        cn, cy, cp, cz = CAMERA_PRESETS[st.cam_idx]
                        st.yaw_deg, st.pitch_deg, st.zoom = cy, cp, cz
                        st.status_msg = f"Camera: {cn}"
                    elif ch in ("d", "D"):
                        if st.compare_snap is None:
                            st.compare_snap = copy.deepcopy(st.snapshot_look())
                            st.compare_active = True
                            st.status_msg = "Ghost A saved! Tweak to compare A|B (d=off)"
                        elif st.compare_active:
                            st.compare_active = False
                            st.status_msg = "Compare OFF (d=snap again)"
                        else:
                            st.compare_snap = copy.deepcopy(st.snapshot_look())
                            st.compare_active = True
                            st.status_msg = "Updated Ghost A snapshot (A|B)"
                    elif ch in ("s", "S"):
                        st.save_preset()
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
                st.yaw_deg = (st.yaw_deg + 24.0 * dt) % 360.0
            if not st.paused and st.scene.clips:
                dur = max(0.05, st.scene.clips[st.clip_idx % len(st.scene.clips)].duration)
                st.anim_t = (st.anim_t + dt * st.anim_speed) % dur

            term_sz = shutil.get_terminal_size((100, 28))
            vp_cols = max(30, min(52, term_sz.columns // 2))
            vp_rows = max(14, min(24, term_sz.lines - 2))
            panel_col = vp_cols + 3
            panel_w = max(30, term_sz.columns - panel_col)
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
                seq = _emit_ansi_halfblock(rgb, cols=min(48, vp_cols), pos=(1, 1))
            sys.stdout.write(seq)

            if is_tty:
                lines = build_panel_lines(st, width=panel_w, max_rows=vp_rows)
                buf = [f"\x1b[{ri + 1};{panel_col}H\x1b[K{ln}" for ri, ln in enumerate(lines)]
                sys.stdout.write("".join(buf))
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
            sys.stdout.write("\x1b[?25h\n")
            sys.stdout.flush()
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive 2-zone Terminal 3D Character Studio (Kitty GPU EGL / ANSI).")
    ap.add_argument("glb", help="Path to character .glb file")
    ap.add_argument("--preset", default="", help="Optional Studio Preset JSON v2 to load")
    ap.add_argument("--size", type=int, default=384, help="Render size in px (default: 384)")
    ap.add_argument("--fps", type=float, default=15.0, help="Target FPS (default: 15)")
    ap.add_argument("--ansi", action="store_true", help="Force ANSI half-block fallback")
    ap.add_argument("--png", action="store_true", help="Use PNG f=100 instead of raw f=24 Kitty frames")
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
