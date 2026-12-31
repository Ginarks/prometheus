"""In-terminal Live 3D Build Watcher & Kitty Popup Renderer (`gintools/live_watch.py`).

Reuses our in-house 3D engine (`cli_viewer` + `gpu_renderer` + `studio_inspect` + `character_qa`)
and the upgraded in-place Kitty Graphics Protocol emitter (`i=<id>, C=1, f=24/f=100`, ANSI half-block
fallback) so you can watch Prometheus build/modify `.glb` assets live in a side pane or popup overlay
with zero flicker, zero VRAM leak, zero Blender, and zero browser!
"""
from __future__ import annotations

import argparse
import json
import os
import select
import shutil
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
    _emit_ansi_halfblock,
    _emit_kitty_rgb,
    _kitty_delete_image,
    _supports_kitty,
    load_glb_scene,
    render_frame as cpu_render_frame,
)
from gintools.gpu_renderer import try_create_gpu_renderer
from gintools.studio_inspect import _apply_preset_to_scene

DEFAULT_KITTY_IMAGE_ID = 77


@dataclass
class LiveAssetState:
    """Tracks the currently watched GLB, hot-reloads on file change, and reads latest event stage."""

    target: Path | None = None
    watch_dir: Path | None = None
    events_path: Path | None = None
    preset: dict[str, Any] | None = None
    all_layers: bool = False
    max_tex_dim: int = 256
    scene: GLBScene | None = None
    gpu: Any = None
    audit: dict[str, Any] = field(default_factory=dict)
    last_sig: tuple[str, int, int] = ("", 0, 0)
    last_stage: str = ""
    backend: str = "CPU"

    def close(self) -> None:
        if self.gpu is not None:
            try:
                self.gpu.close()
            except Exception:
                pass
            self.gpu = None

    def _pick_target(self) -> Path | None:
        if self.target is not None:
            return self.target if self.target.is_file() else None
        if self.watch_dir is not None and self.watch_dir.is_dir():
            glbs = [p for p in self.watch_dir.glob("*.glb") if p.is_file()]
            if glbs:
                return max(glbs, key=lambda p: p.stat().st_mtime_ns)
        return None

    def read_latest_stage(self) -> str:
        if self.events_path is None or not self.events_path.is_file():
            return self.last_stage
        try:
            with self.events_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                sz = fh.tell()
                fh.seek(max(0, sz - 4096))
                tail = fh.read().decode("utf-8", errors="ignore").splitlines()
            for raw in reversed(tail):
                if not raw.strip().startswith("{"):
                    continue
                ev = json.loads(raw)
                st = ev.get("stage") or ev.get("tool") or ev.get("event") or ""
                if st:
                    self.last_stage = str(st)[:42]
                    break
        except Exception:
            pass
        return self.last_stage

    def poll_reload(self, *, force: bool = False, width: int = 384, height: int = 384) -> bool:
        """Hot-reload GLB scene + GPU renderer if target file appeared or changed."""
        cand = self._pick_target()
        if cand is None:
            return False
        st = cand.stat()
        sig = (str(cand.resolve()), st.st_mtime_ns, st.st_size)
        if not force and sig == self.last_sig and self.scene is not None:
            return False
        self.close()
        scene = load_glb_scene(cand, max_tex_dim=self.max_tex_dim)
        from gintools.world_inspect import _clean_actor_prims_only, audit_world_glb, is_world_or_composed_glb

        self.is_world = is_world_or_composed_glb(cand)
        if self.is_world:
            if not self.all_layers:
                scene.prims = _clean_actor_prims_only(scene.prims)
            morph_w, hs = {}, 1.0
            try:
                self.audit = audit_world_glb(cand)
            except Exception:
                self.audit = {"ok": False, "grade": "WORLD", "issues": [], "warnings": []}
        else:
            morph_w, hs = _apply_preset_to_scene(scene, self.preset, all_layers=self.all_layers)
            try:
                self.audit = audit_character_glb(cand)
            except Exception:
                self.audit = {"ok": False, "grade": "?", "issues": [], "warnings": []}
        self.scene = scene
        self._morph_w = morph_w
        self._height_scale = hs
        self.gpu = try_create_gpu_renderer(scene, width=width, height=height)
        self.backend = "GPU EGL" if self.gpu is not None else "CPU"
        self.target = cand if self.target is not None else None
        self.last_sig = sig
        return True

    def render_rgb(
        self,
        *,
        width: int = 384,
        height: int = 384,
        yaw_deg: float = 18.0,
        pitch_deg: float = 6.0,
        zoom: float = 1.08,
        clip_idx: int = 0,
        t_sec: float = 0.0,
        mode: str = "textured",
    ) -> np.ndarray:
        """Render a frame with a crisp dark HUD strip showing name, stage, backend & QA badge."""
        if self.scene is None:
            canvas = Image.new("RGB", (width, height), (14, 20, 28))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, height // 2 - 8), "Waiting for .glb asset...", fill=(148, 163, 184))
            return np.asarray(canvas, dtype=np.uint8)
        morph_w = getattr(self, "_morph_w", {})
        hs = getattr(self, "_height_scale", 1.0)
        eff_pitch = max(28.0, pitch_deg) if getattr(self, "is_world", False) else pitch_deg
        eff_zoom = min(0.92, zoom) if getattr(self, "is_world", False) else zoom
        if self.gpu is not None:
            rgb = self.gpu.render(
                width=width,
                height=height,
                yaw_deg=yaw_deg,
                pitch_deg=eff_pitch,
                zoom=eff_zoom,
                clip_idx=clip_idx,
                t_sec=t_sec,
                morph_weights=morph_w,
                height_scale=hs,
                mode=mode,
                bg_rgb=(15, 21, 30),
            )
        else:
            rgb = cpu_render_frame(
                self.scene,
                width=width,
                height=height,
                yaw_deg=yaw_deg,
                pitch_deg=eff_pitch,
                zoom=eff_zoom,
                clip_idx=clip_idx,
                t_sec=t_sec,
                morph_weights=morph_w,
                mode=mode,
                bg_rgb=(15, 21, 30),
            )
        return _stamp_hud_bar(
            rgb,
            name=self.scene.path.name,
            backend=self.backend,
            clip=(
                f"walk={self.audit.get('walkable_pct', 0)}%"
                if getattr(self, "is_world", False)
                else (self.scene.clips[clip_idx % len(self.scene.clips)].name if self.scene.clips else "Rest")
            ),
            grade=str(self.audit.get("grade", "?")),
            stage=self.read_latest_stage(),
            mode=mode,
        )


def _stamp_hud_bar(
    rgb: np.ndarray,
    *,
    name: str,
    backend: str,
    clip: str,
    grade: str,
    stage: str = "",
    mode: str = "textured",
) -> np.ndarray:
    """Draw a compact translucent status bar along the top & bottom of the frame."""
    im = Image.fromarray(rgb)
    w, h = im.size
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, w, 20), fill=(10, 15, 22))
    g_col = (
        (110, 231, 183) if grade == "PASS"
        else ((125, 211, 252) if grade == "WORLD"
              else ((196, 181, 253) if grade == "COMPOSED"
                    else ((253, 224, 71) if grade == "WARN" else (248, 113, 113))))
    )
    top_txt = f"{name[:22]} · {backend} · {clip[:12]} · {mode}"
    draw.text((6, 4), top_txt, fill=(215, 232, 246))
    draw.text((max(w - len(grade) * 7 - 8, 6), 4), grade, fill=g_col)
    if stage:
        draw.rectangle((0, h - 18, w, h), fill=(10, 15, 22))
        draw.text((6, h - 14), f"stage: {stage[:38]}", fill=(147, 197, 253))
    return np.asarray(im, dtype=np.uint8)


def emit_popup_frame(
    rgb: np.ndarray,
    *,
    use_kitty: bool | None = None,
    image_id: int = DEFAULT_KITTY_IMAGE_ID,
    cols: int | None = None,
    rows: int | None = None,
    pos: tuple[int, int] | None = None,
    raw_rgb: bool = False,
) -> str:
    """Encode an RGB frame for in-place Kitty popup replacement (or ANSI half-block fallback)."""
    kitty = _supports_kitty() if use_kitty is None else bool(use_kitty)
    if kitty:
        return _emit_kitty_rgb(
            rgb,
            image_id=image_id,
            placement_id=1,
            cols=cols,
            rows=rows,
            pos=pos,
            no_cursor_move=True,
            raw_rgb=raw_rgb,
        )
    return _emit_ansi_halfblock(rgb, cols=cols or 68, pos=pos)


def run_live_watch(
    target: str | Path | None = None,
    *,
    watch_dir: str | Path | None = None,
    preset_path: str | Path | None = None,
    events_path: str | Path | None = None,
    width: int = 384,
    height: int = 384,
    fps: float = 12.0,
    spin_deg_s: float = 28.0,
    force_ansi: bool = False,
    popup_pos: tuple[int, int] | None = None,
    popup_cols: int | None = None,
    popup_rows: int | None = None,
    raw_rgb: bool = False,
    max_frames: int = 0,
    all_layers: bool = False,
) -> int:
    """Run an interactive zero-flicker live 3D watcher in Kitty (or any ANSI terminal)."""
    preset = None
    if preset_path:
        preset = json.loads(Path(preset_path).expanduser().read_text(encoding="utf-8"))
    ev_p = Path(events_path).expanduser() if events_path else (Path(__file__).resolve().parent.parent / "data" / "events.jsonl")
    st = LiveAssetState(
        target=Path(target).expanduser() if target else None,
        watch_dir=Path(watch_dir).expanduser() if watch_dir else None,
        events_path=ev_p if ev_p.is_file() else None,
        preset=preset,
        all_layers=all_layers,
    )
    use_kitty = (not force_ansi) and _supports_kitty()
    modes = ("textured", "clay", "wire")
    mode_idx = 0
    clip_idx = 0
    yaw = 18.0
    t_anim = 0.0
    paused = False
    is_tty = sys.stdin.isatty() and max_frames == 0
    old_tty = None
    dt_target = 1.0 / max(1.0, min(30.0, float(fps)))
    frames = 0

    try:
        if is_tty:
            old_tty = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
        st.poll_reload(force=True, width=width, height=height)
        last_t = time.perf_counter()
        last_poll = last_t
        while True:
            now = time.perf_counter()
            dt = max(0.001, min(0.25, now - last_t))
            last_t = now
            if now - last_poll >= 0.75:
                st.poll_reload(width=width, height=height)
                last_poll = now
            if is_tty:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch in ("q", "Q", "\x1b"):
                        break
                    if ch == " ":
                        paused = not paused
                    elif ch in ("h", "a"):
                        yaw -= 12.0
                    elif ch in ("l", "d"):
                        yaw += 12.0
                    elif ch in ("c", "C") and st.scene and st.scene.clips:
                        clip_idx = (clip_idx + 1) % len(st.scene.clips)
                    elif ch in ("m", "M"):
                        mode_idx = (mode_idx + 1) % len(modes)
                    elif ch in ("r", "R"):
                        st.poll_reload(force=True, width=width, height=height)
            if not paused:
                yaw = (yaw + spin_deg_s * dt) % 360.0
                if st.scene and st.scene.clips:
                    dur = max(0.05, st.scene.clips[clip_idx % len(st.scene.clips)].duration)
                    t_anim = (t_anim + dt) % dur
            rgb = st.render_rgb(
                width=width,
                height=height,
                yaw_deg=yaw,
                clip_idx=clip_idx,
                t_sec=t_anim,
                mode=modes[mode_idx],
            )
            term_sz = shutil.get_terminal_size((96, 30))
            cols = popup_cols or (min(64, term_sz.columns - 2) if use_kitty else min(80, term_sz.columns - 2))
            rows = popup_rows or (min(26, term_sz.lines - 2) if use_kitty else None)
            pos = popup_pos or ((1, 1) if use_kitty else None)
            seq = emit_popup_frame(
                rgb,
                use_kitty=use_kitty,
                image_id=DEFAULT_KITTY_IMAGE_ID,
                cols=cols,
                rows=rows,
                pos=pos,
                raw_rgb=raw_rgb,
            )
            if is_tty:
                foot = f"\x1b[{term_sz.lines};1H\x1b[2K\x1b[90mLive Watch · Space pause · h/l orbit · c clip · m mode · r reload · q quit\x1b[0m"
                sys.stdout.write("\x1b[?2026h" + seq + foot + "\x1b[?2026l")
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
            sys.stdout.write(_kitty_delete_image(DEFAULT_KITTY_IMAGE_ID))
        if is_tty:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live in-terminal 3D build watcher (in-place Kitty Graphics / ANSI fallback).")
    ap.add_argument("glb", nargs="?", default="", help="Path to .glb file to watch")
    ap.add_argument("--dir", default="", help="Watch directory for the newest .glb instead of a single file")
    ap.add_argument("--preset", default="", help="Optional Studio Preset JSON v2 path")
    ap.add_argument("--fps", type=float, default=12.0, help="Target refresh FPS (default: 12)")
    ap.add_argument("--spin", type=float, default=28.0, help="Turntable spin deg/sec (default: 28)")
    ap.add_argument("--size", type=int, default=384, help="Render width/height in pixels (default: 384)")
    ap.add_argument("--ansi", action="store_true", help="Force ANSI half-block fallback even in Kitty")
    ap.add_argument("--raw-rgb", action="store_true", help="Use uncompressed Kitty f=24 RGB frames (faster local pipes)")
    ap.add_argument("--frames", type=int, default=0, help="Render N frames and exit (useful for tests/benchmarks)")
    ap.add_argument("--all-layers", action="store_true", help="Show all layers stacked when no --preset is given")
    args = ap.parse_args(argv)
    if not args.glb and not args.dir:
        ap.error("Provide a .glb path or --dir <folder>")
    return run_live_watch(
        args.glb or None,
        watch_dir=args.dir or None,
        preset_path=args.preset or None,
        width=args.size,
        height=args.size,
        fps=args.fps,
        spin_deg_s=args.spin,
        force_ansi=args.ansi,
        raw_rgb=args.raw_rgb,
        max_frames=args.frames,
        all_layers=args.all_layers,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
