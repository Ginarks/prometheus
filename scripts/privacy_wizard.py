#!/usr/bin/env python3
"""Interactive setup wizard for NanoGPT online/hybrid mode, Mullvad/Tor guard, and Whisper voice."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.settings import DEFAULT_SETTINGS_PATH, load_settings, save_settings, update_settings
from core.state import BASE_DIR
from engine.media_ops import _find_whisper_model, _preflight_whisper_backend
from engine.remote import (
    DEFAULT_NANOGPT_URL,
    check_mullvad_status,
    check_tor_socks,
    fetch_nanogpt_balance,
    fetch_remote_models,
    normalize_online_mode,
    normalize_remote_lane,
    normalize_require_vpn,
    resolve_remote_api_key,
    verify_vpn_guard,
)
from scripts.init_env import upsert_env_text

WHISPER_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"


def _prompt(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{text}{suffix}: ").strip()
    except EOFError:
        return default
    return ans or default


def _check_monero_sync_line() -> str:
    log_p = Path.home() / ".bitmonero" / "bitmonero.log"
    if not log_p.is_file():
        return "not found (~/.bitmonero/bitmonero.log absent)"
    try:
        tail = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
    except OSError:
        return "unreadable"
    for line in reversed(tail):
        if "Synced " in line or "SYNCHRONIZED" in line:
            return line.split("Synced ", 1)[-1].strip() if "Synced " in line else line.strip()
    return tail[-1].strip() if tail else "empty"


def _download_whisper_base(dest: Path, *, require_vpn: str = "off") -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, _ = verify_vpn_guard(require_vpn)
    if require_vpn != "off" and not ok:
        print(f"  [!] Skipping automatic download (require_vpn={require_vpn} blocked).")
        return False
    tmp = dest.with_suffix(".part")
    curl_bin = shutil.which("curl")
    tor_proxy = ""
    if require_vpn == "tor":
        tor_proxy = os.environ.get("GIN_WEB_PROXY", "").strip() or "socks5h://127.0.0.1:9050"
    print(f"  Downloading {WHISPER_BASE_URL} -> {dest} ...")
    if curl_bin:
        cmd = [curl_bin, "-fL", "--connect-timeout", "20", "--retry", "3", "--progress-bar"]
        if tor_proxy:
            cmd += ["--proxy", tor_proxy]
        cmd += ["-o", str(tmp), WHISPER_BASE_URL]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 10_000_000:
            tmp.replace(dest)
            return True
        tmp.unlink(missing_ok=True)
        if tor_proxy:
            print("  [!] Tor-proxied curl download failed — refusing clearnet fallback.")
            return False
        print("  [!] curl download failed or incomplete, trying Python fallback...")
    elif tor_proxy:
        print("  [!] curl missing with require_vpn=tor — refusing clearnet download.")
        return False

    req = urllib.request.Request(WHISPER_BASE_URL, headers={"User-Agent": "gintools/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        if tmp.is_file() and tmp.stat().st_size > 10_000_000:
            tmp.replace(dest)
            return True
        print("  [!] Downloaded file too small / incomplete.")
        tmp.unlink(missing_ok=True)
        return False
    except Exception as exc:
        print(f"  [!] Download failed: {exc}")
        tmp.unlink(missing_ok=True)
        return False

def _ensure_python_whisper_fallback(
    wh_bin: str | None,
    model_path: str,
    *,
    require_vpn: str = "off",
) -> tuple[bool, str]:
    """Install prebuilt `pywhispercpp` wheel into active Python env if `whisper-cli` is unusable."""
    import importlib.util

    ok_be, be_msg = _preflight_whisper_backend(wh_bin, model_path)
    if ok_be:
        return True, be_msg
    if "libggml" not in be_msg and wh_bin is not None:
        return False, be_msg
    eff_vpn = (require_vpn or "off").strip().lower() or "off"
    if eff_vpn != "off":
        ok_vpn, vpn_reason = verify_vpn_guard(eff_vpn)
        if not ok_vpn:
            return False, f"skipping pip install pywhispercpp (require_vpn={eff_vpn} blocked: {vpn_reason})"
    cmd = [sys.executable, "-m", "pip", "install", "--quiet"]
    env = dict(os.environ)
    if eff_vpn == "tor":
        if importlib.util.find_spec("socks") is None:
            return False, "PySocks missing with require_vpn=tor — refusing clearnet pip install pywhispercpp"
        tor_proxy = os.environ.get("GIN_WEB_PROXY", "").strip() or "socks5h://127.0.0.1:9050"
        cmd.extend(["--proxy", tor_proxy])
        env["ALL_PROXY"] = tor_proxy
        env["HTTP_PROXY"] = tor_proxy
        env["HTTPS_PROXY"] = tor_proxy
    cmd.append("pywhispercpp")
    print("  [voice] system whisper-cli missing/broken — installing prebuilt `pywhispercpp` in .venv...")
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode == 0:
        return _preflight_whisper_backend(wh_bin, model_path)
    return False, "could not install pywhispercpp automatically (`pip install pywhispercpp`)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prometheus privacy, online API & Whisper setup wizard")
    parser.add_argument("--whisper", action="store_true", help="Only download/configure Whisper ggml-base.bin model")
    args = parser.parse_args(argv)
    env_path = BASE_DIR / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)

    from engine.remote import is_termux
    from scripts.init_env import parse_env_values

    raw_existing = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else ""
    existing_env = parse_env_values(raw_existing)
    on_phone = is_termux()
    default_vpn = normalize_require_vpn(
        os.environ.get("GIN_REQUIRE_VPN")
        or existing_env.get("GIN_REQUIRE_VPN")
        or ("tor" if on_phone else "mullvad")
    )

    if args.whisper:
        wh_model = _find_whisper_model()
        target_w = Path(wh_model) if wh_model else (Path.home() / ".cache" / "whisper" / "ggml-base.bin")
        if not wh_model and not _download_whisper_base(target_w, require_vpn=default_vpn):
            return 1
        env_path.write_text(upsert_env_text(raw_existing, {"GIN_WHISPER_MODEL": str(target_w)}), encoding="utf-8")
        wh_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or shutil.which("whisper")
        if on_phone:
            ok_be, be_msg = _preflight_whisper_backend(wh_bin, str(target_w))
        else:
            ok_be, be_msg = _ensure_python_whisper_fallback(wh_bin, str(target_w), require_vpn=default_vpn)
        if ok_be:
            print(f"  [✓] Whisper model ready ({be_msg}): {target_w}")
        else:
            print(f"  [✓] Saved Whisper model: {target_w}")
            print(f"  [!] Backend note: {be_msg}")
        return 0
    print("=== Prometheus Privacy, Online & Voice Wizard ===")
    print()

    ok_tor, tor_msg = check_tor_socks()
    ok_mul, mul_msg = check_mullvad_status()
    mono_msg = _check_monero_sync_line()
    print(f"  Tor SOCKS5  : {'OK' if ok_tor else 'OFF'} ({tor_msg})")
    print(f"  Mullvad VPN : {'OK' if ok_mul else 'OFF'} ({mul_msg})")
    print(f"  Monero Node : {mono_msg}")

    wh_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or shutil.which("whisper")
    wh_model = _find_whisper_model()
    print(f"  Whisper CLI : {wh_bin or 'missing'}")
    print(f"  Whisper GGUF: {wh_model or 'missing (~/.cache/whisper/ggml-base.bin)'}")
    print()

    env_updates: dict[str, str] = {}
    default_online = normalize_online_mode(
        os.environ.get("GIN_ONLINE_MODE") or existing_env.get("GIN_ONLINE_MODE") or "offline"
    )
    default_lane = normalize_remote_lane(
        os.environ.get("GIN_REMOTE_LANE") or existing_env.get("GIN_REMOTE_LANE") or "coding"
    )
    vpn_mode = normalize_require_vpn(_prompt("Fail-closed VPN guard (mullvad / tor / off)", default_vpn))
    online_mode = normalize_online_mode(_prompt("Default online mode (offline / hybrid / online)", default_online))
    lane = normalize_remote_lane(_prompt("Remote model lane (coding / uncensored / tee)", default_lane))

    if on_phone:
        cur_t_stt = (os.environ.get("GIN_TERMUX_STT") or existing_env.get("GIN_TERMUX_STT") or "mic").strip().lower()
        pick_stt = _prompt("Termux STT backend (mic / android)", cur_t_stt).strip().lower()
        env_updates["GIN_TERMUX_STT"] = "android" if pick_stt == "android" else "mic"
        if env_updates["GIN_TERMUX_STT"] == "mic" and not shutil.which("ffmpeg"):
            print("  [!] ffmpeg missing for Termux mic pipeline -> pkg install ffmpeg")

    if not wh_model:
        ans_w = _prompt("Download multilingual Whisper ggml-base.bin (~142MB) for /voice? (Y/n)", "y").lower()
        if ans_w in ("y", "yes"):
            target_w = Path.home() / ".cache" / "whisper" / "ggml-base.bin"
            if _download_whisper_base(target_w, require_vpn=vpn_mode):
                env_updates["GIN_WHISPER_MODEL"] = str(target_w)
                print(f"  [✓] Saved Whisper model: {target_w}")
    else:
        env_updates["GIN_WHISPER_MODEL"] = wh_model

    if env_updates.get("GIN_WHISPER_MODEL"):
        if on_phone:
            ok_be, be_msg = _preflight_whisper_backend(wh_bin, env_updates["GIN_WHISPER_MODEL"])
        else:
            ok_be, be_msg = _ensure_python_whisper_fallback(wh_bin, env_updates["GIN_WHISPER_MODEL"], require_vpn=vpn_mode)
        print(f"  [{'✓' if ok_be else '!'}] Whisper backend: {be_msg}")

    print()
    existing_key = resolve_remote_api_key()
    key_prompt = "Paste NanoGPT API key (Enter to keep existing)" if existing_key else "Paste NanoGPT API key (sk-nano-...)"
    entered_key = getpass.getpass(f"{key_prompt}: ").strip()
    eff_key = entered_key or existing_key
    if entered_key:
        env_updates["GIN_REMOTE_API_KEY"] = entered_key

    env_updates["GIN_REMOTE_URL"] = existing_env.get("GIN_REMOTE_URL") or DEFAULT_NANOGPT_URL
    env_updates["GIN_ONLINE_MODE"] = online_mode
    env_updates["GIN_REQUIRE_VPN"] = vpn_mode
    env_updates["GIN_REMOTE_LANE"] = lane

    selected_model = ""
    ok_guard, guard_msg = verify_vpn_guard(vpn_mode)
    if eff_key and ok_guard:
        print("\n  Probing NanoGPT over active privacy guard...")
        try:
            bal = fetch_nanogpt_balance(api_key=eff_key, require_vpn=vpn_mode)
            print(f"  [✓] Balance: {json.dumps(bal)}")
        except Exception as exc:
            print(f"  [!] Balance probe note: {exc}")
        models = fetch_remote_models(api_key=eff_key, require_vpn=vpn_mode, lane=lane, limit=8)
        if models:
            print(f"  Top '{lane}' models:")
            for idx, m in enumerate(models, 1):
                print(f"    {idx}. {m['id']}")
            pick = _prompt("Pick model number or paste slug (Enter = lane default)", "").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(models):
                selected_model = models[int(pick) - 1]["id"]
            elif pick:
                selected_model = pick
            if selected_model:
                env_updates["GIN_REMOTE_MODEL"] = selected_model
    elif online_mode != "offline" and not ok_guard:
        print(f"\n  [!] Privacy guard '{vpn_mode}' is currently blocked ({guard_msg}) — skipping network probe.")

    if env_updates:
        raw_env = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else ""
        new_env = upsert_env_text(raw_env, env_updates)
        env_path.write_text(new_env, encoding="utf-8")
        try:
            os.chmod(env_path, 0o600)
        except OSError:
            pass
        print(f"  [✓] Updated {env_path} (chmod 0600)")

    cur_settings = load_settings(DEFAULT_SETTINGS_PATH)
    update_settings(
        DEFAULT_SETTINGS_PATH,
        {
            "online_mode": online_mode,
            "require_vpn": vpn_mode,
            "remote_provider": "nanogpt",
            "remote_lane": lane,
            "remote_model": selected_model or cur_settings.get("remote_model", ""),
        },
    )
    print(f"  [✓] Updated {DEFAULT_SETTINGS_PATH}")
    print("\nDone! Launch `gin` and run `/online` or `/voice` to test.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
