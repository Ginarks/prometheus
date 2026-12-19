"""Slash command handlers for media previews, /open, /img, /3d, /see, and /voice STT."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cli import ReplSession


def handle_open_cmd(session: ReplSession, arg: str = "") -> None:
    from core.state import BASE_DIR
    from engine.fs_ops import resolve_cwd_path

    raw = (arg or "").strip()
    target: Path | None = None
    if raw:
        target = resolve_cwd_path(raw, session.state.cwd)
    else:
        candidates: list[Path] = []
        for base in (Path(session.state.cwd or "."), BASE_DIR):
            assets_dir = base / "assets"
            if assets_dir.is_dir():
                for ext in ("*.preview.png", "*.png", "*.jpg", "*.webp", "*.glb"):
                    candidates.extend(assets_dir.glob(ext))
        if candidates:
            target = max(candidates, key=lambda p: p.stat().st_mtime)

    if target is None or not target.exists():
        session._println("  [open] no file found (pass a path or generate an asset with /img or /3d first)")
        return

    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin" and shutil.which("open"):
            subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            session._println(f"  [open] file ready at: {target}")
            return
    except OSError as exc:
        session._println(f"  [open] error opening {target}: {exc}")
        return
    session._println(f"  [open] opened {target}")


def handle_view_cmd(session: ReplSession, arg: str = "") -> None:
    """Open a text file in the scrollable Vim Visual viewer (or print numbered lines in non-TTY)."""
    from engine.fs_ops import resolve_cwd_path

    raw = (arg or "").strip()
    if not raw:
        session._println("  [view] usage: /view <path>  (scroll with j/k, select with v/V, press Enter to attach @path#L..)")
        return
    target = resolve_cwd_path(raw, session.state.cwd)
    if not target.is_file():
        session._println(f"  [view] file not found: {target}")
        return
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        session._println(f"  [view] cannot read {target}: {exc}")
        return
    if b"\x00" in raw_bytes[:512]:
        session._println(f"  [view] binary file cannot be opened as text: {target}")
        return
    text_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    try:
        rel_label = str(target.relative_to(Path(session.state.cwd).resolve()))
    except Exception:
        rel_label = raw
    if session.async_term is not None:
        session.async_term.open_file_viewer(rel_label, text_lines)
        return
    for i, ln in enumerate(text_lines[:120], start=1):
        session._println(f"  {i:>4}│ {ln}")
    if len(text_lines) > 120:
        session._println(f"  ... (+{len(text_lines) - 120} more lines)")


def emit_inline_preview(session: ReplSession, target: str | Any, *, force: bool = False) -> bool:
    """Render an inline terminal preview (yazi-style Kitty/iTerm2/Sixel/half-block) when appropriate."""
    from ui.img_preview import render_image_preview

    mode = getattr(session, "preview_mode", "auto")
    auto_prev = bool(getattr(session, "auto_preview", True))
    if (mode == "off" or not auto_prev) and not force:
        return False
    is_tty = bool(session.async_term is not None or session.ui.is_interactive)
    if not is_tty and not force:
        return False

    p = Path(target)
    if not p.is_file():
        return False
    max_cols = int(getattr(session, "preview_max_cols", 52))
    max_rows = int(getattr(session, "preview_max_rows", 18))
    payload, proto, _is_raw = render_image_preview(
        p,
        mode="blocks" if (mode == "off" and force) else mode,
        max_cols=max_cols,
        max_rows=max_rows,
    )
    if not payload:
        return False

    if session.async_term is not None:
        session.async_term.write_above_prompt(f"  [preview:{proto}] {p.name}")
        session.async_term.write_raw_above_prompt(payload)
    elif is_tty:
        session.out.write(f"  [preview:{proto}] {p.name}\n{payload}")
        session.out.flush()
    else:
        session._println(f"  [preview:{proto}] {p.name}")
        session._println(payload.rstrip("\n"))
    return True


def emit_inline_preview_for_tool_output(session: ReplSession, output: str) -> bool:
    """Detect previewable image paths emitted by preview / gen_img / gen_3d and render inline."""
    text = output or ""
    if not text:
        return False
    seen: list[str] = []
    for pat in (
        r"\[preview\]\s+shown\s+([^\s(]+)",
        r"preview=([^\s)]+)",
        r"\[img\]\s+generated\s+([^\s(]+)",
    ):
        for m in re.finditer(pat, text):
            cand = m.group(1)
            if cand not in seen:
                seen.append(cand)
    shown = False
    for cand in seen:
        if emit_inline_preview(session, cand):
            shown = True
    return shown


def handle_preview_cmd(session: ReplSession, arg: str = "") -> None:
    from core.settings import VALID_PREVIEW_MODES, normalize_preview_mode
    from core.state import BASE_DIR
    from ui.img_preview import detect_image_protocol, resolve_preview_target

    cleaned = (arg or "").strip()
    low = cleaned.lower()
    if low in VALID_PREVIEW_MODES or low in ("halfblock", "half-block", "ansi", "symbols"):
        norm = normalize_preview_mode(low)
        session.preview_mode = norm
        session.save_runtime_settings()
        eff = detect_image_protocol(norm)
        session._println(f"  [preview] mode={norm} (effective={eff})")
        return

    target = resolve_preview_target(cleaned, cwd=session.state.cwd, base_dir=BASE_DIR)
    if target is None:
        session._println("  [preview] no image found (pass a path or run /img or /3d first)")
        return
    if not emit_inline_preview(session, target, force=True):
        session._println(f"  [preview] unable to render inline preview for {target}")


def handle_voice_cmd(session: ReplSession, arg: str = "") -> str | None:
    """Record local speech (auto-stopping on silence) and return transcribed text."""
    from engine.media_ops import native_listen

    secs = max(3, min(60, int(getattr(session, "voice_max_sec", 25))))
    if (arg or "").strip():
        try:
            secs = max(1, min(60, int(arg.strip().split()[0])))
        except ValueError:
            session._println(f"  [voice] usage: /voice [max_seconds={secs}]")
            return None
    sil = float(getattr(session, "voice_silence_sec", 1.2))
    use_vad = bool(getattr(session, "voice_vad", True))
    mode_txt = f"auto-stops on {sil:.1f}s silence; max {secs}s" if use_vad else f"fixed {secs}s"
    session._println(f"  [voice] listening ({mode_txt})...")
    listen_kw: dict[str, Any] = {}
    if abs(sil - 1.2) > 1e-6:
        listen_kw["silence_seconds"] = sil
    if not use_vad:
        listen_kw["use_vad"] = False
    ok, text = native_listen(seconds=secs, cwd=session.state.cwd, **listen_kw)
    if not ok:
        session._println(f"  [voice] {text}")
        return None
    session._println(f"  [voice] heard: {text}")
    return text


def handle_asset_cmd(session: ReplSession, kind: str, arg: str) -> None:
    from engine.asset_ops import native_gen_3d, native_gen_img
    from engine.fs_ops import resolve_cwd_path
    from engine.media_ops import native_see

    cleaned = (arg or "").strip()
    def _asset_progress(stage: str) -> None:
        if hasattr(session, "worker"):
            session.worker.set_stage(stage)
        session._dock_cache_ts = 0.0
        session._println(f"  [{kind}] {stage}...")
        if session.async_term is not None:
            session.async_term.refresh_dock()

    if kind == "img":
        if not cleaned:
            session._println("  [img] usage: /img <prompt> [| out.png] [| WxH]")
            return
        try:
            res = native_gen_img(
                cleaned,
                cwd=session.state.cwd,
                server_manager=session.server_manager,
                state=session.state,
                on_progress=_asset_progress,
            )
        finally:
            if hasattr(session, "worker"):
                session.worker.set_stage("")
        session._println(f"  {res}")
        m = re.search(r"\[img\] generated ([^\s(]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
    elif kind == "3d":
        if not cleaned:
            session._println("  [3d] usage: /3d <prompt> [| out.glb] [| img:ref.png]  (or blender:<prompt>)")
            return
        try:
            res = native_gen_3d(
                cleaned,
                cwd=session.state.cwd,
                server_manager=session.server_manager,
                state=session.state,
                on_progress=_asset_progress,
            )
        finally:
            if hasattr(session, "worker"):
                session.worker.set_stage("")
        session._println(f"  {res}")
        m = re.search(r"preview=([^\s)]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
    elif kind == "see":
        if not cleaned:
            session._println("  [see] usage: /see <image_path> [| question]")
            return
        raw_path = cleaned.split("|", 1)[0].strip() if "|" in cleaned else cleaned.split(maxsplit=1)[0]
        img_target = resolve_cwd_path(raw_path, session.state.cwd)
        if Path(img_target).is_file():
            emit_inline_preview(session, img_target)
        res = native_see(cleaned, cwd=session.state.cwd, base_url=session.server_manager.base_url)
        session._println(f"  {res}")
