"""Preflight environment, local LLM, GGUF VRAM offload, and toolchain health checks (`gin --doctor`)."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import GinConfig, get_env_first, load_runtime_config  # noqa: E402
from engine.adapters import load_dotenv  # noqa: E402
from engine.hardware import compute_n_cpu_moe, detect_vram, read_gguf_layout  # noqa: E402
from engine.sandbox import is_bwrap_available  # noqa: E402


def _extract_model_path(argv: list[str]) -> str:
    for idx, tok in enumerate(argv):
        if tok in ("-m", "--model") and idx + 1 < len(argv):
            return os.path.expanduser(argv[idx + 1].strip())
        if tok.startswith("--model="):
            return os.path.expanduser(tok.split("=", 1)[1].strip())
    return ""


def _check_http_health(url: str, timeout: float = 1.5) -> tuple[bool, str]:
    clean = url.strip().rstrip("/")
    if not clean:
        return False, "no server URL configured"
    for suffix in ("/health", "/api/tags", "/v1/models"):
        try:
            with urllib.request.urlopen(f"{clean}{suffix}", timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    return True, f"online ({clean}{suffix} HTTP {resp.status})"
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            return False, f"HTTP {exc.code} from {clean}{suffix}"
        except (OSError, urllib.error.URLError, ValueError):
            continue
    return False, f"offline at {clean} (start llama-server or set GIN_LLAMA_CMD for autostart)"


def collect_doctor_checks(
    cfg: GinConfig | None = None,
    *,
    check_server: bool = True,
    settings_path: str | os.PathLike[str] | None = None,
) -> tuple[bool, list[tuple[str, str, str]]]:
    """Run local preflight diagnostics and return (core_ok, [(status, label, detail), ...])."""
    from core.settings import DEFAULT_SETTINGS_PATH, load_settings

    eff = cfg or load_runtime_config()
    eff_settings = load_settings(settings_path or DEFAULT_SETTINGS_PATH)
    autonomy_val = eff.default_autonomy if cfg is not None else str(eff_settings["autonomy"])
    prefer_val = eff.prefer_device if cfg is not None else str(eff_settings["prefer_device"])
    spec_val = eff.spec_mode if cfg is not None else str(eff_settings["spec_mode"])
    reason_val = eff.reasoning_effort if cfg is not None else str(eff_settings["reasoning_effort"])
    auto_test_val = bool(eff.auto_test) if cfg is not None else bool(eff_settings["auto_test"])
    items: list[tuple[str, str, str]] = []
    core_ok = True

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 11):
        items.append(("ok", "Python", py_ver))
    else:
        core_ok = False
        items.append(("fail", "Python", f"{py_ver} (requires >= 3.11)"))

    has_rich = importlib.util.find_spec("rich") is not None
    if has_rich:
        items.append(("ok", "rich", "installed"))
    else:
        core_ok = False
        items.append(("fail", "rich", "missing (run: pip install 'rich>=13.0')"))

    vram = detect_vram()
    gib = 1024 ** 3
    if vram is not None:
        items.append(
            (
                "ok",
                "GPU / VRAM",
                f"dedicated {vram.free_bytes / gib:.1f}/{vram.total_bytes / gib:.1f} GiB free | "
                f"GTT {vram.gtt_free_bytes / gib:.1f}/{vram.gtt_total_bytes / gib:.1f} GiB ({vram.source})",
            )
        )
    else:
        items.append(("warn", "GPU / VRAM", "no GPU telemetry detected (CPU or unsupported probe)"))

    server_url = get_env_first("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL", default="http://127.0.0.1:8080")
    live_model_id = ""
    if check_server:
        up, detail = _check_http_health(server_url)
        items.append(("ok" if up else "warn", "LLM Server", detail))
        if up:
            try:
                from engine.server import fetch_server_model_info

                minfo = fetch_server_model_info(server_url, timeout=1.5)
                live_model_id = str(minfo.get("id") or "")
                if live_model_id:
                    meta_bits = [live_model_id]
                    if int(minfo.get("n_ctx") or 0) > 0:
                        meta_bits.append(f"n_ctx={int(minfo['n_ctx'])}")
                    if minfo.get("ftype"):
                        meta_bits.append(str(minfo["ftype"]))
                    n_p = int(minfo.get("n_params") or 0)
                    if n_p >= 1_000_000_000:
                        meta_bits.append(f"{n_p / 1e9:.1f}B params")
                    port_lbl = server_url.rsplit(":", 1)[-1].split("/", 1)[0] if ":" in server_url else "live"
                    items.append(("ok", f"Live :{port_lbl}", " | ".join(meta_bits)))
            except Exception:
                pass
    else:
        items.append(("info", "LLM Server", f"configured at {server_url} (--no-server skipped health check)"))

    raw_cmd = get_env_first("GIN_LLM_CMD", "GIN_LLAMA_CMD", "GIN_LLM_CMD_XL", "GIN_LLAMA_CMD_XL")
    model_override = get_env_first(
        "GIN_MODEL_BALANCED",
        "GIN_MODEL_CAVEMAN",
        "GIN_MODEL_BEST",
        "GIN_MODEL_XL",
        "GIN_MODEL_FAST",
        "GIN_MODEL_XS",
    )
    gguf_label = "GGUF Fallback" if live_model_id else "GGUF Model"
    if raw_cmd:
        try:
            argv = shlex.split(raw_cmd)
        except ValueError:
            argv = raw_cmd.split()
        has_jinja = "--jinja" in argv
        items.append(
            (
                "ok" if has_jinja else "warn",
                "Tool Calling",
                "--jinja enabled" if has_jinja else "missing --jinja in GIN_LLAMA_CMD (native tool_calls disabled)",
            )
        )
        mpath_str = model_override or _extract_model_path(argv)
        if mpath_str:
            mpath = Path(os.path.expanduser(mpath_str))
            if mpath.is_file():
                uses_cache_fit = any(
                    tok in ("--moe-cache-fit", "--fit-target") or tok.startswith("--fit-target=")
                    for tok in argv
                )
                layout = read_gguf_layout(mpath)
                if uses_cache_fit:
                    size_txt = f" ({layout[0] / gib:.1f} GiB)" if layout else ""
                    fit_txt = next((argv[i + 1] for i, t in enumerate(argv) if t == "--fit-target" and i + 1 < len(argv)), "")
                    fit_note = f"moe-cache-fit (target={fit_txt})" if fit_txt else "moe-cache-fit"
                    items.append(("ok", gguf_label, f"{mpath.name}{size_txt} -> {fit_note}"))
                else:
                    pref = prefer_val if prefer_val != "default" else "gpu"
                    n_moe, moe_note = compute_n_cpu_moe(mpath, argv, prefer=pref, vram_info=vram)
                    if layout:
                        tot_b, layers = layout
                        moe_msg = moe_note or (f"n_cpu_moe={n_moe}/{layers}" if n_moe is not None else f"layers={layers}")
                        items.append(("ok", gguf_label, f"{mpath.name} ({tot_b / gib:.1f} GiB) -> {moe_msg}"))
                    else:
                        items.append(("ok", gguf_label, f"{mpath.name} present"))
            else:
                items.append(("warn", gguf_label, f"path not found: {mpath}"))
    elif model_override:
        mpath = Path(os.path.expanduser(model_override))
        items.append(("ok" if mpath.is_file() else "warn", "Model File", str(mpath)))
    else:
        items.append(("info", "Managed Cmd", "unset (adopting external OpenAI-compatible server if running)"))

    opt_bins = [
        name
        for name in ("git", "ruff", "node", "cargo", "go", "blender", "whisper-cli")
        if shutil.which(name) is not None
    ]
    bwrap_txt = "yes" if is_bwrap_available() else "no"
    items.append(("info", "Toolchain", f"git/bins=[{', '.join(opt_bins) or 'none'}] | bwrap={bwrap_txt}"))
    img_backend = get_env_first("GIN_IMG_CMD", "GIN_SD_CMD", "GIN_COMFY_URL")
    mesh_backend = get_env_first("GIN_3D_CMD")
    blender_bin = shutil.which("blender")
    has_blender = blender_bin is not None
    blender_note = "no-preview"
    if has_blender and blender_bin is not None:
        try:
            b_proc = subprocess.run([blender_bin, "--version"], capture_output=True, text=True, timeout=5)
            if b_proc.returncode == 0:
                blender_note = "blender"
            else:
                b_err = (b_proc.stderr or b_proc.stdout or "").strip().splitlines()[-1:] or ["error"]
                blender_note = f"blender broken ({b_err[0][:60]})"
        except Exception:
            blender_note = "blender"
    items.append(("info", "2D Gen (/img)", img_backend.split()[0] if img_backend else "not configured (run gin --setup)"))
    items.append(
        (
            "info",
            "3D Gen (/3d)",
            f"AI ({mesh_backend.split()[0]}) + {blender_note}"
            if mesh_backend
            else (blender_note if has_blender else "not configured"),
        )
    )
    items.append(
        (
            "info",
            "Runtime",
            f"autonomy={autonomy_val} | compute={prefer_val} | spec={spec_val} | reason={reason_val} | auto_test={auto_test_val}",
        )
    )
    try:
        from engine.power import format_power_compact, read_power_snapshot

        p_snap = read_power_snapshot()
        if p_snap is not None:
            items.append(("info", "Power", format_power_compact(p_snap)))
    except Exception:
        pass

    from engine.media_ops import _find_whisper_model, _preflight_whisper_backend, list_audio_sources
    from engine.remote import is_termux, normalize_online_mode, normalize_require_vpn, resolve_remote_api_key, verify_vpn_guard

    termux_stt_mode = (os.environ.get("GIN_TERMUX_STT", "").strip().lower() or "mic")
    if is_termux():
        t_tools = [
            n
            for n in (
                "termux-clipboard-set",
                "termux-open",
                "termux-tts-speak",
                "termux-microphone-record",
                "termux-battery-status",
                "ffmpeg",
            )
            if shutil.which(n)
        ]
        bridge_txt = "unknown"
        try:
            from engine.media_ops import _termux_api_app_running

            bridge_txt = "ok" if _termux_api_app_running() else "stopped"
        except Exception:
            bridge_txt = "unknown"
        items.append((
            "info",
            "Platform",
            f"Termux/Android | bridge={bridge_txt} | stt={termux_stt_mode} | tools=[{', '.join(t_tools) or 'missing'}]",
        ))
        if bridge_txt == "stopped":
            items.append((
                "warn",
                "Termux:API",
                "bridge did not answer termux-battery-status — open Termux:API once & set Battery to Unrestricted",
            ))

    wh_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or shutil.which("whisper")
    wh_model = _find_whisper_model()
    ok_be, be_msg = _preflight_whisper_backend(wh_bin, wh_model)
    has_t_mic = bool(shutil.which("termux-microphone-record"))
    has_ff = bool(shutil.which("ffmpeg"))
    if ok_be and be_msg.startswith("python:"):
        items.append(("ok", "Voice (/voice)", f"{be_msg} STT ready"))
    elif is_termux() and has_t_mic and not has_ff:
        items.append(("warn", "Voice (/voice)", "termux-microphone-record found, but ffmpeg missing -> pkg install ffmpeg"))
    elif ok_be and is_termux() and has_t_mic and termux_stt_mode != "android":
        items.append(("ok", "Voice (/voice)", f"termux-mic + ffmpeg + {be_msg}"))
    elif ok_be:
        items.append(("ok", "Voice (/voice)", f"{os.path.basename(wh_bin or '')} + {Path(wh_model).name if wh_model else 'model'}"))
    elif is_termux() and shutil.which("termux-speech-to-text"):
        items.append((
            "warn",
            "Voice (/voice)",
            "termux-speech-to-text only (may crash com.termux.api 0.54.1 on Android 17 — install ffmpeg + Whisper or set CloudSTT)",
        ))
    elif wh_bin:
        items.append(("warn", "Voice (/voice)", be_msg))
    else:
        items.append(("info", "Voice (/voice)", be_msg))

    def_src, all_srcs = list_audio_sources()
    mics = [s for s in all_srcs if not s["name"].endswith(".monitor")]
    if mics:
        active = next((s for s in mics if s["name"] == def_src), None)
        if active:
            desc = active.get("desc") or active["name"]
            if active.get("mute", "no").lower() == "yes":
                items.append(("warn", "Microphone", f"{desc} is MUTED -> run `/voice mic`"))
            elif "camera" in desc.lower() and any("camera" not in (m.get("desc") or m["name"]).lower() for m in mics):
                items.append(("warn", "Microphone", f"default is webcam ({desc}) — run `/voice mic` to pick dedicated mic"))
            else:
                items.append(("ok", "Microphone", f"{desc}"))

    resolv_p = Path("/etc/resolv.conf")
    if resolv_p.is_file() and shutil.which("mullvad"):
        try:
            r_txt = resolv_p.read_text(encoding="utf-8", errors="replace")
            if "100.100.100.100" in r_txt:
                items.append(
                    (
                        "warn",
                        "DNS/VPN",
                        "/etc/resolv.conf uses Tailscale (100.100.100.100) which breaks Mullvad DNS -> sudo tailscale set --accept-dns=false && sudo systemctl restart NetworkManager",
                    )
                )
        except OSError:
            pass

    on_mode = normalize_online_mode(str(eff_settings.get("online_mode") or "offline"))
    vpn_mode = normalize_require_vpn(str(eff_settings.get("require_vpn") or "mullvad"))
    rem_prov = str(eff_settings.get("remote_provider") or "nanogpt")
    rem_lane = str(eff_settings.get("remote_lane") or "coding")
    rem_mem = str(eff_settings.get("remote_memory") or "tee")
    ok_vpn, vpn_msg = verify_vpn_guard(vpn_mode)
    has_key = bool(resolve_remote_api_key())
    items.append(
        (
            "ok" if (on_mode == "offline" or (ok_vpn and has_key)) else "warn",
            "Privacy/Net",
            f"mode={on_mode} | provider={rem_prov} | lane={rem_lane} | vpn={vpn_mode} ({vpn_msg}) | mem={rem_mem} | api_key={'set' if has_key else 'unset'}",
        )
    )

    from engine.memory_ops import MEMORY_DB_PATH, TOOL_PATTERN_MAX_ROWS
    from engine.trace_log import is_tracing_enabled, open_traces_db, resolve_traces_path

    done_vt_ids: set[int] = set()
    mem_cnt = 0
    pat_cnt = 0
    mem_db_err = ""
    if MEMORY_DB_PATH.is_file():
        import sqlite3

        try:
            mconn = sqlite3.connect(f"file:{MEMORY_DB_PATH}?mode=ro", uri=True, timeout=3.0)
            try:
                tbls = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                mem_cnt = int(mconn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]) if "memories" in tbls else 0
                pat_cnt = int(mconn.execute("SELECT COUNT(*) FROM tool_patterns").fetchone()[0]) if "tool_patterns" in tbls else 0
                if "consolidation_state" in tbls:
                    done_vt_ids = {
                        int(r[0])
                        for r in mconn.execute(
                            "SELECT source_id FROM consolidation_state WHERE source_table = 'verified_trajectories'"
                        ).fetchall()
                    }
            finally:
                mconn.close()
        except Exception as exc:
            mem_db_err = str(exc)

    if is_tracing_enabled():
        tr_path = resolve_traces_path()
        try:
            conn = open_traces_db(tr_path)
            vt_ids = [
                int(r[0])
                for r in conn.execute("SELECT id FROM verified_trajectories WHERE verified = 1").fetchall()
            ]
            conn.close()
            new_cnt = sum(1 for vid in vt_ids if vid not in done_vt_ids)
            extra = f" ({new_cnt} new -> /consolidate)" if new_cnt > 0 else ""
            items.append(("ok", "Traces", f"{tr_path} ({len(vt_ids)} verified{extra})"))
        except Exception as exc:
            items.append(("warn", "Traces", f"{tr_path} (error: {exc})"))
    else:
        items.append(("info", "Traces", "off (set GIN_TRACES=1 or GIN_TRACES_DB=...)"))

    if MEMORY_DB_PATH.is_file():
        if mem_db_err:
            items.append(("warn", "Memory DB", f"{MEMORY_DB_PATH} (error: {mem_db_err})"))
        elif pat_cnt > TOOL_PATTERN_MAX_ROWS:
            items.append(
                (
                    "warn",
                    "Memory DB",
                    f"{mem_cnt} memories | {pat_cnt:,} tool_patterns (>{TOOL_PATTERN_MAX_ROWS:,}; run `python -m engine.memory_ops --prune`)",
                )
            )
        else:
            items.append(("ok", "Memory DB", f"{mem_cnt} memories | {pat_cnt:,} tool_patterns"))

    return core_ok, items


def format_doctor_report(core_ok: bool, items: list[tuple[str, str, str]]) -> str:
    markers = {"ok": "[✓]", "warn": "[!]", "fail": "[✗]", "info": "[·]"}
    lines = ["=== gintools preflight (--doctor) ==="]
    for status, label, detail in items:
        lines.append(f"  {markers.get(status, '[·]')} {label:<12}: {detail}")
    lines.append(f"Result: {'READY' if core_ok else 'MISSING CORE REQUIREMENTS'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight hardware, GGUF, and server diagnostics")
    parser.add_argument("--no-server", action="store_true", help="Skip live HTTP /health probe")
    args = parser.parse_args(argv)
    load_dotenv()
    ok, items = collect_doctor_checks(check_server=not args.no_server)
    print(format_doctor_report(ok, items))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
