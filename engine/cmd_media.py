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


_HASH_LINES_RE = re.compile(r"^(.+?)#L?(\d+)(?:-L?(\d+))?$")
_COLON_LINES_RE = re.compile(r"^(.+?):(\d+)(?:-(\d+))?$")


def parse_path_and_lines(raw: str) -> tuple[str, int | None, int | None]:
    """Parse `@path`, `path#L10-L40`, `path:10-40`, or `path 10 40` into `(clean_path, start, end)`."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        return "", None, None

    m = _HASH_LINES_RE.match(cleaned)
    if m:
        s_ln = max(1, int(m.group(2)))
        e_ln = max(s_ln, int(m.group(3))) if m.group(3) else None
        return m.group(1).strip(), s_ln, e_ln

    m = _COLON_LINES_RE.match(cleaned)
    if m and not Path(cleaned).exists():
        s_ln = max(1, int(m.group(2)))
        e_ln = max(s_ln, int(m.group(3))) if m.group(3) else None
        return m.group(1).strip(), s_ln, e_ln

    toks = cleaned.split()
    if len(toks) >= 2 and re.fullmatch(r"\d+(?:-\d+)?", toks[-1]):
        if len(toks) >= 3 and toks[-2].isdigit() and toks[-1].isdigit():
            path_part = " ".join(toks[:-2]).lstrip("@").strip()
            s_ln = max(1, int(toks[-2]))
            e_ln = max(s_ln, int(toks[-1]))
            return path_part, s_ln, e_ln
        path_part = " ".join(toks[:-1]).lstrip("@").strip()
        if "-" in toks[-1]:
            a, b = toks[-1].split("-", 1)
            s_ln = max(1, int(a))
            e_ln = max(s_ln, int(b))
            return path_part, s_ln, e_ln
        s_ln = max(1, int(toks[-1]))
        return path_part, s_ln, None

    return cleaned.lstrip("@").strip(), None, None


def handle_open_cmd(session: ReplSession, arg: str = "") -> None:
    from core.state import BASE_DIR
    from engine.fs_ops import resolve_cwd_path

    raw_path, _s_ln, _e_ln = parse_path_and_lines(arg)
    target: Path | None = None
    if raw_path:
        target = resolve_cwd_path(raw_path, session.state.cwd)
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
        elif shutil.which("termux-open"):
            subprocess.Popen(["termux-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
    """Open a text file (optionally at `#Lstart-Lend` / `:start-end` / `start end`) in viewer or print chunk."""
    from engine.fs_ops import resolve_cwd_path

    raw_path, start_line, end_line = parse_path_and_lines(arg)
    if not raw_path:
        session._println("  [view] usage: /view <@path[#L10-L40|10 40]>  (j/k scroll, v/V select -> Enter @quote)")
        return
    target = resolve_cwd_path(raw_path, session.state.cwd)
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
        rel_label = raw_path
    if session.async_term is not None:
        session.async_term.open_file_viewer(rel_label, text_lines, start_line=start_line or 1)
        return
    s_idx = max(0, (start_line or 1) - 1)
    e_idx = min(len(text_lines), end_line) if end_line is not None else min(len(text_lines), s_idx + 120)
    for i in range(s_idx, e_idx):
        session._println(f"  {i + 1:>4}│ {text_lines[i]}")
    if e_idx < len(text_lines):
        session._println(f"  ... (+{len(text_lines) - e_idx} more lines)")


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
    max_cols = int(getattr(session, "preview_max_cols", 68))
    max_rows = int(getattr(session, "preview_max_rows", 24))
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


_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})


def handle_preview_cmd(session: ReplSession, arg: str = "") -> None:
    from core.settings import VALID_PREVIEW_MODES, normalize_preview_mode
    from core.state import BASE_DIR
    from engine.fs_ops import resolve_cwd_path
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

    raw_path, start_line, end_line = parse_path_and_lines(cleaned)
    if raw_path:
        cand = resolve_cwd_path(raw_path, session.state.cwd)
        if cand.is_file() and (cand.suffix.lower() not in _IMAGE_SUFFIXES or start_line is not None):
            try:
                raw_bytes = cand.read_bytes()
            except OSError as exc:
                session._println(f"  [preview] cannot read {cand}: {exc}")
                return
            if b"\x00" not in raw_bytes[:512]:
                lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
                s_idx = max(0, (start_line or 1) - 1)
                e_idx = min(len(lines), end_line) if end_line is not None else min(len(lines), s_idx + 60)
                session._println(f"  [preview] {cand.name} (L{s_idx + 1}-L{max(s_idx + 1, e_idx)}/{len(lines)}):")
                for i in range(s_idx, e_idx):
                    session._println(f"  {i + 1:>4}│ {lines[i]}")
                return

    target = resolve_preview_target(raw_path, cwd=session.state.cwd, base_dir=BASE_DIR)
    if target is None:
        session._println("  [preview] no file/image found (pass @path[#L10-L40] or run /img or /3d first)")
        return
    if not emit_inline_preview(session, target, force=True):
        session._println(f"  [preview] unable to render inline preview for {target}")


def handle_voice_cmd(session: ReplSession, arg: str = "") -> str | None:
    """Record speech (live-streaming into bottom prompt in TTY) and return transcript in non-TTY."""
    from engine.media_ops import list_audio_sources, native_listen, set_default_audio_source

    raw_arg = (arg or "").strip()
    parts = raw_arg.split(None, 1)
    sub = parts[0].lower() if parts else ""

    if sub in ("setup", "install", "download"):
        from scripts.privacy_wizard import main as pw_main

        session._println("  [voice] downloading/configuring Whisper ggml-base.bin...")
        rc = pw_main(["--whisper"])
        session._println("  [voice] Whisper ready! Try `/voice`" if rc == 0 else "  [voice] Whisper setup failed (check network/curl)")
        return None

    if sub in ("mic", "mics", "source", "sources"):
        query = parts[1].strip() if len(parts) > 1 else ""
        if not query or query.lower() in ("list", "show", "status"):
            default_src, all_sources = list_audio_sources()
            mics = [s for s in all_sources if not s["name"].endswith(".monitor")]
            if not mics:
                session._println("  [voice] no capture microphones found (is pipewire-pulse / pactl running?)")
                return None
            session._println("  [voice] capture microphones (use `/voice mic <#|name>` to switch default):")
            for idx, src in enumerate(mics, 1):
                mark = "*" if src["name"] == default_src else " "
                vol = src.get("volume", "").split(",", 1)[0].strip()
                mute_tag = " [MUTED]" if src.get("mute", "no").lower() == "yes" else ""
                desc = src.get("desc") or src["name"]
                session._println(f"   {mark} {idx}. {desc}{mute_tag} ({vol or 'unknown vol'}) [{src['name']}]")
            return None
        ok_m, msg_m = set_default_audio_source(query)
        session._println(f"  [voice] {'✓ ' if ok_m else '✗ '}{msg_m}")
        return None

    from engine.media_ops import (
        _pid_is_alive,
        cancel_termux_recording,
        load_termux_voice_state,
        start_termux_recording,
        stop_and_transcribe_termux_recording,
    )

    active_rec = getattr(session, "_termux_rec_file", None)
    disk_state = load_termux_voice_state() if not active_rec else None
    disk_pid = int((disk_state or {}).get("pid") or 0)
    disk_path = str((disk_state or {}).get("m4a_path") or "").strip() or None
    other_live_owner = bool(disk_path and disk_pid and disk_pid != os.getpid() and _pid_is_alive(disk_pid))
    effective_rec = active_rec or (disk_path if disk_path and not other_live_owner else None)

    if sub in ("cancel", "abort"):
        if effective_rec:
            session._termux_rec_file = None
            ok_c, msg_c = cancel_termux_recording(effective_rec)
            session._println(f"  [voice] {msg_c}" if ok_c else f"  [voice] {msg_c}")
            return None
        if other_live_owner:
            session._println(
                f"  [voice] another live session (pid {disk_pid}) owns the active recording — cancel it there"
            )
            return None
        session._println("  [voice] no active recording to cancel")
        return None

    if sub in ("stop", "done", "end") or (not raw_arg and effective_rec):
        if effective_rec:
            session._termux_rec_file = None
            session._println("  [voice] stopping & transcribing...")
            ok, text = stop_and_transcribe_termux_recording(effective_rec)
            if not ok:
                session._println(f"  [voice] {text}")
                return None
            term = getattr(session, "async_term", None)
            if term is not None:
                term.set_prompt_buffer(text, enter_insert=True)
                session._println("  [voice] ready in prompt (edit or press Enter)")
                return None
            session._println(f"  [voice] heard: {text}")
            return text
        if other_live_owner:
            session._println(
                f"  [voice] another live session (pid {disk_pid}) owns the active recording — stop it there"
            )
            return None
        session._println("  [voice] no active recording to stop")
        return None

    if other_live_owner:
        session._println(
            f"  [voice] termux microphone already recording (pid {disk_pid}) — run `/voice stop` there first"
        )
        return None

    raw_max = int(getattr(session, "voice_max_sec", 0) or 0)
    secs = max(1, raw_max) if raw_max > 0 else 0
    if raw_arg:
        try:
            secs = max(1, int(raw_arg.split()[0]))
        except ValueError:
            session._println("  [voice] usage: /voice [seconds|stop|cancel|mic [name]|setup]")
            return None
    sil = float(getattr(session, "voice_silence_sec", 5.0))
    use_vad = bool(getattr(session, "voice_vad", True))
    # Don't announce "listening" if no recognizer can resolve — fail fast, loudly.
    mic_pipeline_ready = False
    try:
        from engine.media_ops import _termux_mic_pipeline_ready

        mic_pipeline_ready = _termux_mic_pipeline_ready()
    except Exception:  # pragma: no cover - probe is best-effort
        mic_pipeline_ready = False
    if shutil.which("termux-speech-to-text") and not mic_pipeline_ready:
        try:
            from engine.media_ops import _termux_stt_available

            stt_ok, stt_msg = _termux_stt_available()
        except Exception:  # pragma: no cover - probe is best-effort
            stt_ok, stt_msg = True, ""
        if not stt_ok:
            session._println(f"  [voice] {stt_msg}")
            session._println(
                "  [voice] falling back to typed input (your text is untouched)"
            )
            return None
    if mic_pipeline_ready and secs == 0:
        ok_start, rec_file, err_start = start_termux_recording()
        if not ok_start or not rec_file:
            session._println(f"  [voice] {err_start}")
            return None
        session._termux_rec_file = rec_file
        session._println("  [voice] recording (unlimited) — run `/voice` again to stop & transcribe (or `/voice cancel`)")
        return None
    if mic_pipeline_ready:
        mode_txt = f"recording fixed {secs}s via mic"
    else:
        mode_txt = (
            f"auto-stops on {sil:.1f}s silence; max {secs}s"
            if use_vad
            else f"fixed {secs}s"
        )
    session._println(f"  [voice] listening ({mode_txt})...")
    listen_kw: dict[str, Any] = {}
    if abs(sil - 5.0) > 1e-6:
        listen_kw["silence_seconds"] = sil
    if not use_vad:
        listen_kw["use_vad"] = False

    term = getattr(session, "async_term", None)
    if term is not None:
        listen_kw["on_partial"] = lambda txt: term.set_prompt_buffer(txt, enter_insert=True)

    ok, text = native_listen(seconds=secs, cwd=session.state.cwd, **listen_kw)
    if not ok:
        if "no whisper model found" in text:
            session._println(f"  [voice] {text} -> run `/voice setup` or `gin --setup-whisper`")
        else:
            session._println(f"  [voice] {text}")
        return None
    if term is not None:
        term.set_prompt_buffer(text, enter_insert=True)
        session._println("  [voice] ready in prompt (edit or press Enter)")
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

    from engine.conv_vars import auto_record_asset_vars, expand_conv_vars

    cleaned = expand_conv_vars(cleaned, getattr(session.state, "conv_vars", None))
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
                online_mode=getattr(session, "online_mode", None),
                require_vpn=getattr(session, "require_vpn", None),
            )
        finally:
            if hasattr(session, "worker"):
                session.worker.set_stage("")
        auto_record_asset_vars(getattr(session.state, "conv_vars", None), "gen_img", res)
        session._println(f"  {res}")
        m = re.search(r"\[img\] generated ([^\s(]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
        if not res.lstrip().lower().startswith("error:"):
            from engine.ux_actions import actions_for_img, emit_session_actions

            img_p = m.group(1) if m else (getattr(session.state, "conv_vars", {}) or {}).get("LAST_IMG", "")
            emit_session_actions(session, actions_for_img(img_p))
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
                online_mode=getattr(session, "online_mode", None),
                require_vpn=getattr(session, "require_vpn", None),
            )
        finally:
            if hasattr(session, "worker"):
                session.worker.set_stage("")
        auto_record_asset_vars(getattr(session.state, "conv_vars", None), "gen_3d", res)
        session._println(f"  {res}")
        m = re.search(r"preview=([^\s)]+)", res)
        if m:
            emit_inline_preview(session, m.group(1))
        if not res.lstrip().lower().startswith("error:"):
            from engine.ux_actions import actions_for_3d, emit_session_actions

            cv = getattr(session.state, "conv_vars", None) or {}
            emit_session_actions(session, actions_for_3d(cv.get("LAST_3D", ""), cv.get("LAST_PREVIEW", "")))
    elif kind == "see":
        if not cleaned:
            session._println(
                "  [see] usage: /see <@image_or_3d_path> [| fast|detailed|ocr|ui|3d|diff|meta] [| zoom:face|hands|...] [| compare:<other>] [| question]"
            )
            return
        from engine.vision_ops import parse_see_request

        parsed_see = parse_see_request(cleaned)
        if parsed_see.primary_path:
            img_target = resolve_cwd_path(parsed_see.primary_path, session.state.cwd)
            if Path(img_target).is_file() and Path(img_target).suffix.lower() not in (".glb", ".gltf", ".obj", ".stl"):
                emit_inline_preview(session, img_target)
        res = native_see(
            cleaned,
            cwd=session.state.cwd,
            base_url=session.server_manager.base_url,
            online_mode=getattr(session, "online_mode", None),
            require_vpn=getattr(session, "require_vpn", None),
        )
        session._println(f"  {res}")
        if not res.lstrip().lower().startswith("error:"):
            from engine.ux_actions import actions_for_see, emit_session_actions

            emit_session_actions(session, actions_for_see(parsed_see.primary_path, mode=parsed_see.mode))
