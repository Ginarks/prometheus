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


def _split_open_tokens(raw_arg: str) -> list[str]:
    """Split `/open` arguments into individual targets (handles quotes, `@files`, commas, and spaces)."""
    import shlex

    cleaned = (raw_arg or "").strip()
    if not cleaned:
        return []
    try:
        toks = shlex.split(cleaned)
    except ValueError:
        toks = cleaned.split()
    out: list[str] = []
    for tok in toks:
        # Allow comma-separated `@a.png,@b.glb` without breaking filenames containing commas if they exist.
        if "," in tok and not Path(tok.lstrip("@")).exists():
            for piece in tok.split(","):
                p = piece.strip()
                if p:
                    out.append(p)
        elif tok.strip():
            out.append(tok.strip())
    return out


def _resolve_open_target(raw_tok: str, cwd: str | None) -> tuple[list[Path], str | None, str | None]:
    """Resolve one `/open` token into `(paths, url, error_msg)` supporting URLs, globs, `@quickfiles`, and dirs."""
    import glob as _glob
    from engine.fs_ops import resolve_cwd_path

    tok = (raw_tok or "").strip()
    if not tok:
        return [], None, None
    low = tok.lower()
    if low.startswith(("http://", "https://", "file://")):
        return [], tok, None

    raw_path, _s_ln, _e_ln = parse_path_and_lines(tok)
    if not raw_path:
        return [], None, None

    # Glob expansion (e.g. `assets/*.png` or `@assets/*.glb`)
    if any(ch in raw_path for ch in ("*", "?", "[")):
        base = Path(cwd).expanduser() if cwd else Path.cwd()
        pat = str((base / raw_path) if not Path(raw_path).is_absolute() else Path(raw_path).expanduser())
        matches = sorted(Path(p) for p in _glob.glob(pat, recursive=True) if Path(p).exists())
        if not matches:
            return [], None, f"no files matched '{raw_path}'"
        return matches, None, None

    direct = resolve_cwd_path(raw_path, cwd)
    if direct.exists():
        return [direct], None, None

    # Quickfile fallback for `@name` or basename shortcuts (e.g. `/open @hero.glb` -> `assets/hero.glb`)
    try:
        from engine.cmd_registry import complete_path_token

        cands = complete_path_token(raw_path, cwd=cwd, at_prefix=False, quickfiles=True, limit=12)
        resolved = [resolve_cwd_path(c.rstrip("/"), cwd) for c in cands]
        existing = [p for p in resolved if p.exists()]
        if existing:
            exact = [p for p in existing if p.name.lower() == Path(raw_path).name.lower()]
            if exact:
                return [exact[0]], None, None
            if len(existing) == 1:
                return [existing[0]], None, None
    except Exception:
        pass

    return [], None, f"not found: {raw_path}"


_BLENDER_MESH_EXTS = frozenset({".glb", ".gltf", ".obj", ".stl", ".fbx"})

_BLENDER_PREP_OPEN_SCRIPT = r"""
import sys
from pathlib import Path
import bpy

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
mesh_in = Path(argv[0])
out_blend = Path(argv[1])

# Keep default UI workspaces/screens (do NOT use_empty=True), just remove default Cube.
for ob in list(bpy.data.objects):
    if ob.name in ("Cube",):
        bpy.data.objects.remove(ob, do_unlink=True)

ext = mesh_in.suffix.lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(mesh_in))
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=str(mesh_in))
elif ext == ".stl":
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(mesh_in))
    else:
        bpy.ops.import_mesh.stl(filepath=str(mesh_in))
elif ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(mesh_in))

# Switch 3D viewports to Material Preview so PBR textures display immediately when GUI opens.
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    try:
                        space.shading.type = "MATERIAL"
                    except Exception:
                        pass

out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
print(f"OPEN_BLEND_OK {out_blend}")
"""


def _prep_mesh_blend_for_gui(mesh_path: Path, blender_bin: str) -> tuple[Path | None, str]:
    """Import a 3D mesh (.glb/.gltf/.obj/.stl/.fbx) headlessly into a Material-Preview .blend for reliable GUI open."""
    import tempfile

    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", mesh_path.stem)[:48] or "model"
    out_blend = Path(tempfile.gettempdir()) / f"prom_open_{safe_stem}.blend"
    tmp_script: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="gin_open_mesh_",
            suffix=".py",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(_BLENDER_PREP_OPEN_SCRIPT)
            tmp_script = Path(tf.name)
        proc = subprocess.run(
            [
                blender_bin,
                "-b",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
                "--",
                str(mesh_path),
                str(out_blend),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return None, str(exc)
    finally:
        if tmp_script is not None:
            tmp_script.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_blend.is_file():
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-240:]
        return None, f"blender import prep failed: {err}"
    return out_blend, ""


def _launch_system_viewer(target_str: str) -> tuple[bool, str]:
    """Open one file path, directory, 3D mesh (via Blender), or URL cleanly in the OS default handler (non-blocking)."""
    popen_kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if not sys.platform.startswith("win"):
        popen_kw["start_new_session"] = True
    try:
        is_url = target_str.lower().startswith(("http://", "https://", "file://"))
        if not is_url:
            p = Path(target_str)
            ext = p.suffix.lower()
            blender_bin = shutil.which("blender")
            if ext == ".blend" and blender_bin:
                subprocess.Popen([blender_bin, str(p)], **popen_kw)
                return True, ""
            if ext in _BLENDER_MESH_EXTS and blender_bin:
                prep_blend, prep_err = _prep_mesh_blend_for_gui(p, blender_bin)
                if prep_blend is not None:
                    subprocess.Popen([blender_bin, str(prep_blend)], **popen_kw)
                    return True, ""
                return False, prep_err

        if sys.platform.startswith("win"):
            os.startfile(target_str)  # type: ignore[attr-defined]
            return True, ""
        if sys.platform == "darwin" and shutil.which("open"):
            subprocess.Popen(["open", target_str], **popen_kw)
            return True, ""
        if shutil.which("termux-open"):
            subprocess.Popen(["termux-open", target_str], **popen_kw)
            return True, ""
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", target_str], **popen_kw)
            return True, ""
        return False, "no system opener found (xdg-open/open/termux-open)"
    except OSError as exc:
        return False, str(exc)


def handle_open_cmd(session: ReplSession, arg: str = "") -> None:
    """Open one or more files, `@quickfiles`, globs, directories, URLs, or `$LAST_*` assets in the system viewer."""
    from core.state import BASE_DIR
    from engine.conv_vars import expand_conv_vars
    from engine.fs_ops import resolve_cwd_path

    cv = getattr(session.state, "conv_vars", None) or {}
    expanded = expand_conv_vars((arg or "").strip(), cv)
    tokens = _split_open_tokens(expanded)

    targets: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    truncated = 0
    max_open = 16

    if tokens:
        for tok in tokens:
            paths, url, err = _resolve_open_target(tok, session.state.cwd)
            if err:
                errors.append(err)
                continue
            if url:
                if url not in seen:
                    seen.add(url)
                    targets.append(url)
                continue
            for p in paths:
                key = str(p.resolve())
                if key not in seen:
                    if len(targets) >= max_open:
                        truncated += 1
                        continue
                    seen.add(key)
                    targets.append(str(p))
    else:
        # Bare `/open`: prefer active `$LAST_*` asset vars, then newest asset/media/doc file.
        picked: Path | None = None
        for vkey in ("LAST_PREVIEW", "LAST_IMG", "LAST_3D", "LAST_SNAP"):
            vpath = str(cv.get(vkey) or "").strip()
            if vpath:
                cand = resolve_cwd_path(vpath, session.state.cwd)
                if cand.exists():
                    picked = cand
                    break
        if picked is None:
            candidates: list[Path] = []
            exts = (
                "*.preview.png",
                "*.png",
                "*.jpg",
                "*.jpeg",
                "*.webp",
                "*.gif",
                "*.svg",
                "*.glb",
                "*.gltf",
                "*.obj",
                "*.stl",
                "*.pdf",
                "*.mp4",
                "*.webm",
                "*.html",
            )
            for base in (Path(session.state.cwd or "."), BASE_DIR):
                for folder in (base / "assets", base):
                    if folder.is_dir():
                        for pat in exts:
                            candidates.extend(folder.glob(pat))
            if candidates:
                picked = max(candidates, key=lambda p: p.stat().st_mtime)
        if picked is not None and picked.exists():
            targets.append(str(picked))

    if not targets:
        if errors:
            session._println("  [open] " + "; ".join(errors))
        else:
            session._println("  [open] no file found (pass `@file`, multiple paths, glob, dir, or URL)")
        return

    opened: list[str] = []
    for t in targets:
        ok, err_m = _launch_system_viewer(t)
        if ok:
            opened.append(t)
        else:
            errors.append(f"{t}: {err_m}")

    if opened:
        if len(opened) == 1:
            session._println(f"  [open] opened {opened[0]}")
        else:
            names = ", ".join(Path(x).name if not x.startswith(("http://", "https://")) else x for x in opened)
            session._println(f"  [open] opened {len(opened)} item(s): {names}")
    if truncated:
        session._println(f"  [open] skipped {truncated} extra match(es) (cap={max_open} per command)")
    if errors:
        session._println("  [open] warning: " + "; ".join(errors))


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
            session._println("  [3d] usage: /3d <prompt|world|compose|studio|edit|watch|inspect|char> [| out.glb] [| img:ref.png]  (or blender:<prompt>)")
            return
        head_tok = cleaned.split(None, 1)[0].lower()
        rest_tok = cleaned.split(None, 1)[1].strip() if " " in cleaned else ""
        # Direct in-house Engine Check: `/3d inspect <glb> [| <out.jpg>] [| preset=...,clip=walk]`
        if head_tok == "inspect":
            from engine.asset_ops import native_studio_inspect

            target = rest_tok or (getattr(session.state, "conv_vars", None) or {}).get("LAST_3D", "")
            if not target:
                session._println("  [3d] usage: /3d inspect <model.glb> [| <out.jpg>] [| preset=<p.json>,clip=walk]")
                return
            try:
                res = native_studio_inspect(target, cwd=session.state.cwd, on_progress=_asset_progress)
            finally:
                if hasattr(session, "worker"):
                    session.worker.set_stage("")
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "inspect_3d", res)
            session._println(f"  {res}")
            m = re.search(r"preview=([^\s)]+)", res)
            if m:
                emit_inline_preview(session, m.group(1))
            return
        # Direct WebGL Studio v5 launcher: `/3d studio [<glb>]`
        if head_tok == "studio":
            import subprocess as _sp
            import sys as _sys

            target = rest_tok or (getattr(session.state, "conv_vars", None) or {}).get("LAST_3D", "")
            if not target:
                session._println("  [3d] usage: /3d studio <character.glb>")
                return
            glb_p = resolve_cwd_path(target, session.state.cwd)
            if not glb_p.is_file():
                session._println(f"  [3d] error: glb not found: {glb_p}")
                return
            repo_dir = str(Path(__file__).resolve().parent.parent)
            _sp.Popen(
                [_sys.executable, "-m", "gintools.web_studio", str(glb_p)],
                cwd=repo_dir,
                stdout=_sp.DEVNULL,
                stderr=_sp.DEVNULL,
                start_new_session=True,
            )
            session._println(f"  [3d] launched WebGL Studio v5 for {glb_p.name} (press ? inside browser for shortcuts)")
            return
        # Direct WebGL World Studio launcher: `/3d world-studio [<world.glb>]`
        if head_tok == "world-studio":
            import subprocess as _sp
            import sys as _sys

            target = rest_tok or (getattr(session.state, "conv_vars", None) or {}).get("LAST_3D", "")
            if not target:
                session._println("  [3d] usage: /3d world-studio <world.glb>")
                return
            glb_p = resolve_cwd_path(target, session.state.cwd)
            if not glb_p.is_file():
                session._println(f"  [3d] error: glb not found: {glb_p}")
                return
            repo_dir = str(Path(__file__).resolve().parent.parent)
            _sp.Popen(
                [_sys.executable, "-m", "gintools.web_world_studio", str(glb_p)],
                cwd=repo_dir,
                stdout=_sp.DEVNULL,
                stderr=_sp.DEVNULL,
                start_new_session=True,
            )
            session._println(f"  [3d] launched WebGL World Studio for {glb_p.name}")
            return
        # Direct Terminal 3D Studio (zero-browser 2-zone Kitty/ANSI editor): `/3d edit [<glb>]`
        if head_tok in ("edit", "tui"):
            import subprocess as _sp
            import sys as _sys

            target = rest_tok or (getattr(session.state, "conv_vars", None) or {}).get("LAST_3D", "")
            if not target:
                session._println("  [3d] usage: /3d edit <character.glb>")
                return
            glb_p = resolve_cwd_path(target, session.state.cwd)
            if not glb_p.is_file():
                session._println(f"  [3d] error: glb not found: {glb_p}")
                return
            repo_dir = str(Path(__file__).resolve().parent.parent)
            kitty_bin = shutil.which("kitty")
            if os.environ.get("KITTY_WINDOW_ID") and kitty_bin:
                cmd = [
                    kitty_bin, "@", "launch", "--type=overlay", "--title=Prometheus Terminal 3D Studio",
                    _sys.executable, "-m", "gintools.term_studio", str(glb_p),
                ]
                _sp.Popen(cmd, cwd=repo_dir, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
                session._println(f"  [3d] opened Terminal 3D Studio overlay for {glb_p.name} (1-5 tabs · d A/B · x rand · s save · q quit)")
            else:
                session._println(f"  [3d] run in terminal: python3 -m gintools.term_studio {glb_p}")
            return
        # Direct live in-terminal Kitty/ANSI watcher: `/3d watch [<glb>]`
        if head_tok == "watch":
            import subprocess as _sp
            import sys as _sys

            target = rest_tok or (getattr(session.state, "conv_vars", None) or {}).get("LAST_3D", "")
            repo_dir = str(Path(__file__).resolve().parent.parent)
            if target:
                glb_p = resolve_cwd_path(target, session.state.cwd)
                watch_args = [str(glb_p)]
                lbl = glb_p.name
            else:
                watch_args = ["--dir", str(session.state.cwd or "/tmp")]
                lbl = f"newest .glb in {session.state.cwd or '/tmp'}"
            kitty_bin = shutil.which("kitty")
            if os.environ.get("KITTY_WINDOW_ID") and kitty_bin:
                cmd = [
                    kitty_bin, "@", "launch", "--type=overlay", "--title=Prometheus Live 3D",
                    _sys.executable, "-m", "gintools.live_watch", *watch_args,
                ]
                _sp.Popen(cmd, cwd=repo_dir, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
                session._println(f"  [3d] opened Kitty Live 3D overlay watching {lbl} (q/Esc to close)")
            else:
                session._println(f"  [3d] run in a side pane: python3 -m gintools.live_watch {' '.join(watch_args)}")
            return
        # Dedicated world/scene QA inspector: `/3d world-check <glb> [| qa|showcase] [| <out.jpg>]`
        if head_tok in ("world-check", "worldcheck", "wcheck"):
            from gintools.world_inspect import inspect_world_glb

            if not rest_tok:
                session._println("  [3d] usage: /3d world-check <world_or_scene.glb> [| qa|showcase] [| <out.jpg>]")
                return
            wparts = [p.strip() for p in rest_tok.split("|") if p.strip()]
            wp = resolve_cwd_path(wparts[0], session.state.cwd)
            mode_w = "qa"
            out_img = wp.with_name(f"{wp.stem}_world_qa.jpg")
            for seg in wparts[1:]:
                if seg.lower() in ("qa", "showcase"):
                    mode_w = seg.lower()
                else:
                    out_img = resolve_cwd_path(seg, session.state.cwd)
            wrep = inspect_world_glb(wp, out_img, mode=mode_w)
            aud = wrep["audit"]
            line = (
                f"[world_inspect] {aud['grade']} {wp.name} (walk={aud['walkable_pct']}%, "
                f"steep={aud['steep_pct']}%, water={aud['water_pct']}%, "
                f"pad_std={aud['spawn_flat_std_m']}m, clr={aud.get('spawn_clearance_m')}m, "
                f"actors={aud['actors']}) | preview={wrep['sheet']}"
            )
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "inspect_3d", line)
            session._println(f"  {line}")
            emit_inline_preview(session, str(wrep["sheet"]))
            return
        # Direct procedural modular building generator: `/3d building <cottage|watchtower|temple|outpost> [| <out.glb>]`
        if head_tok in ("building", "bldg"):
            from gintools.building_gen import STYLES, generate_building_glb

            bparts = [p.strip() for p in rest_tok.split("|") if p.strip()]
            if not bparts:
                session._println(f"  [3d] usage: /3d building <{'|'.join(STYLES)}> [| <out.glb>]")
                return
            b_style = bparts[0].lower()
            out_p = resolve_cwd_path(bparts[1], session.state.cwd) if len(bparts) > 1 else resolve_cwd_path(f"building_{b_style}.glb", session.state.cwd)
            brep = generate_building_glb(out_p, style=b_style)
            line = f"[gen_building] generated {out_p} (style={b_style}, tris={brep['triangles']}, {brep['elapsed_ms']}ms)"
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "gen_3d", line)
            session._println(f"  {line}")
            return
        # Direct rigged non-human creature generator: `/3d creature <wolf|flyer|slime|golem> [| <out.glb>]`
        if head_tok in ("creature", "mob"):
            from gintools.creature_gen import CREATURE_TYPES, generate_creature_glb

            cparts = [p.strip() for p in rest_tok.split("|") if p.strip()]
            if not cparts:
                session._println(f"  [3d] usage: /3d creature <{'|'.join(CREATURE_TYPES)}> [| <out.glb>]")
                return
            c_kind = cparts[0].lower()
            out_p = resolve_cwd_path(cparts[1], session.state.cwd) if len(cparts) > 1 else resolve_cwd_path(f"creature_{c_kind}.glb", session.state.cwd)
            crep = generate_creature_glb(out_p, kind=c_kind)
            line = f"[gen_creature] generated {out_p} (kind={c_kind}, anims={','.join(crep['animations'])}, {crep['elapsed_ms']}ms)"
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "gen_3d", line)
            session._println(f"  {line}")
            return
        # Direct live scene composition (world GLB + grounded actors): `/3d compose <world.glb> | <actor.glb>[@x,z][@yaw=deg][; ...] [| <out.glb>] [| inspect=1]`
        if head_tok in ("compose", "place"):
            from engine.asset_ops import native_scene_compose

            if not rest_tok:
                session._println("  [3d] usage: /3d compose <world.glb> | <actor1.glb>[@x,z][@yaw=deg][; <actor2.glb>...] [| <out.glb>] [| inspect=1]")
                return
            try:
                res = native_scene_compose(rest_tok, cwd=session.state.cwd, on_progress=_asset_progress)
            finally:
                if hasattr(session, "worker"):
                    session.worker.set_stage("")
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "scene_compose", res)
            session._println(f"  {res}")
            m = re.search(r"preview=([^\s)|]+)", res)
            if m:
                emit_inline_preview(session, m.group(1))
            return
        # Direct procedural terrain/biome world generator: `/3d world <biome> [| out.glb] [| seed=...,size=...,res=...,inspect=1]`
        if head_tok in ("world", "terrain", "map"):
            from engine.asset_ops import native_gen_world

            if not rest_tok:
                session._println("  [3d] usage: /3d world <island|alpine|temperate|desert|volcanic|forest|cyber> [| <out.glb>] [| seed=42,size=64,res=96,inspect=1]")
                return
            try:
                res = native_gen_world(rest_tok, cwd=session.state.cwd, on_progress=_asset_progress)
            finally:
                if hasattr(session, "worker"):
                    session.worker.set_stage("")
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "gen_world", res)
            session._println(f"  {res}")
            m = re.search(r"preview=([^\s)|]+)", res)
            if m:
                emit_inline_preview(session, m.group(1))
            return
        # Direct 1-command Studio Character builder: `/3d char <male|female> | <out.glb> [| image=...,custom_ref=...]`
        if head_tok in ("char", "character"):
            from engine.asset_ops import native_studio_character

            if not rest_tok:
                session._println("  [3d] usage: /3d char <male|female> | <out.glb> [| image=<ref.png>,custom_ref=<ref.glb>,strength=1.0]")
                return
            try:
                res = native_studio_character(rest_tok, cwd=session.state.cwd, on_progress=_asset_progress)
            finally:
                if hasattr(session, "worker"):
                    session.worker.set_stage("")
            auto_record_asset_vars(getattr(session.state, "conv_vars", None), "studio_char", res)
            session._println(f"  {res}")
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
