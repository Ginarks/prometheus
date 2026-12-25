#!/usr/bin/env python3
"""Interactive or default .env initializer shared by scripts/setup.sh and scripts/setup.ps1."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]


if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def parse_env_values(raw_text: str) -> dict[str, str]:
    """Read active KEY=VALUE pairs from an env file string."""
    vals: dict[str, str] = {}
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip()
    return vals


def upsert_env_text(raw_text: str, updates: dict[str, str]) -> str:
    """Update or uncomment KEY=VALUE lines while preserving unrelated comments and keys."""
    lines = (raw_text or "").splitlines()
    applied: set[str] = set()
    out: list[str] = []

    for line in lines:
        s = line.strip()
        matched_key = None
        for key in updates:
            if re.match(rf"^(?:#\s*)?{re.escape(key)}\s*=", s):
                matched_key = key
                break
        if matched_key is not None and matched_key not in applied:
            out.append(f"{matched_key}={updates[matched_key]}")
            applied.add(matched_key)
        else:
            out.append(line)

    missing = [k for k in updates if k not in applied]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.append("# Custom settings added by init_env")
        for key in missing:
            out.append(f"{key}={updates[key]}")

    return "\n".join(out).rstrip() + "\n"


def _probe_http(url: str, timeout: float = 0.35) -> bool:
    import urllib.error
    import urllib.request

    for suffix in ("/health", "/api/tags", "/v1/models", "/"):
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}{suffix}", timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            return False
        except (OSError, ValueError):
            continue
    return False


def _find_binary(name: str, extra_paths: tuple[Path, ...]) -> Path | None:
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)
    for cand in extra_paths:
        if cand.is_file():
            return cand
    return None


def _scan_ggufs(search_roots: tuple[Path, ...]) -> list[Path]:
    found: list[Path] = []
    seen_targets: set[Path] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.gguf"):
                if "blobs" in p.parts:
                    continue
                if not p.is_file():
                    continue
                low = p.name.lower()
                # Skip multi-part tail shards (only keep shard 1 or single-file GGUFs)
                if re.search(r"-0000[2-9]-of-\d+\.gguf$", low):
                    continue
                target = p.resolve()
                if target in seen_targets:
                    continue
                seen_targets.add(target)
                found.append(p)
        except OSError:
            continue
    found.sort(key=lambda p: p.stat().st_size, reverse=True)
    return found


def _find_first_file(search_roots: tuple[Path, ...], filename: str) -> Path | None:
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob(filename):
                if "blobs" not in p.parts and p.is_file():
                    return p
        except OSError:
            continue
    return None


def discover_local_stack(
    *,
    home_dir: Path | None = None,
    root_dir: Path | None = None,
    probe_network: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Auto-detect local LLM servers, GGUFs, sd-cli/ComfyUI, Hunyuan3D, piper, and VRAM."""
    home = (home_dir or Path.home()).expanduser().resolve()
    root = (root_dir or ROOT_DIR).expanduser().resolve()
    updates: dict[str, str] = {}
    notes: list[str] = []

    live_url = ""
    if probe_network:
        for cand_url, label in (
            ("http://127.0.0.1:8080", "llama-server (:8080)"),
            ("http://127.0.0.1:11434", "Ollama (:11434)"),
            ("http://127.0.0.1:1234", "LM Studio (:1234)"),
        ):
            if _probe_http(cand_url):
                live_url = cand_url
                notes.append(f"Detected running LLM server: {label}")
                break
    if live_url:
        updates["GIN_LLM_URL"] = live_url

    llama_bin = _find_binary(
        "llama-server",
        (
            home / "dev" / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe",
            Path("/usr/local/bin/llama-server"),
        ),
    )
    gguf_roots = (
        home / ".cache" / "huggingface" / "hub",
        home / "models",
        home / "Downloads",
    )
    ggufs = _scan_ggufs(gguf_roots)
    mmproj = next((p for p in ggufs if "mmproj" in p.name.lower()), None)
    sd_gguf = next(
        (
            p
            for p in ggufs
            if any(k in p.name.lower() for k in ("z_image", "z-image", "flux", "sdxl", "sd3"))
        ),
        None,
    )
    sd_enc = next(
        (
            p
            for p in ggufs
            if sd_gguf is not None and p != sd_gguf and ("qwen3-4b" in p.name.lower() or "t5xxl" in p.name.lower())
        ),
        None,
    )
    llm_ggufs = [
        p
        for p in ggufs
        if "mmproj" not in p.name.lower()
        and p != sd_gguf
        and p != sd_enc
        and p.stat().st_size >= 512 * 1024 * 1024
    ]

    if llama_bin and llm_ggufs:
        best_model = llm_ggufs[0]
        b_low = best_model.name.lower()
        if "mistral-5-nano" in b_low or "mxfp4_moe" in b_low:
            cmd = (
                f"{llama_bin} -m {best_model} --no-mmproj --moe-cache-fit --fit-target 5120 "
                f"--load-mode none -c 32768 -np 1 --jinja --alias mistral-5-nano "
                f"--host 127.0.0.1 --port 8080 --temp 1.0 --top-p 1.0 --min-p 0.005"
            )
            updates["GIN_LLM_CMD"] = cmd
            updates["GIN_LLM_CTX"] = "32768"
            notes.append(f"Detected llama-server + Nano MoE GGUF: {best_model.name}")
        else:
            cmd = f"{llama_bin} -m {best_model} --host 127.0.0.1 --port 8080 -ngl 99 -fa on -c 32768 --jinja"
            updates["GIN_LLM_CMD"] = cmd
            updates["GIN_LLM_CTX"] = "32768"
            notes.append(f"Detected llama-server + GGUF model: {best_model.name}")
            if mmproj is not None:
                updates["GIN_VISION_PROJECTOR"] = str(mmproj)
                updates["GIN_VISION_NO_OFFLOAD"] = "1"
                notes.append(f"Detected vision projector (mmproj): {mmproj.name}")

    try:
        from engine.hardware import detect_vram

        vram = detect_vram()
    except Exception:
        vram = None
    if vram is not None:
        total_gib = vram.total_bytes / (1024 ** 3)
        compute_mode = "gpu" if total_gib >= 12.0 else "balanced"
        updates["GIN_COMPUTE_MODE"] = compute_mode
        notes.append(f"Detected GPU ({total_gib:.1f} GiB VRAM) -> compute={compute_mode}")
    elif llama_bin and llm_ggufs:
        updates["GIN_COMPUTE_MODE"] = "cpu-only"

    sd_bin = _find_binary(
        "sd-cli",
        (
            home / "stable-diffusion.cpp" / "build" / "bin" / "sd-cli",
            home / "stable-diffusion.cpp" / "build" / "bin" / "Release" / "sd-cli.exe",
        ),
    )
    if sd_bin and sd_gguf:
        vae_file = _find_first_file(gguf_roots, "ae.safetensors")
        if vae_file and sd_enc:
            updates["GIN_IMG_CMD"] = (
                f"{sd_bin} --diffusion-model {sd_gguf} --vae {vae_file} --llm {sd_enc} "
                f"-p {{prompt}} -o {{out}} -W {{width}} -H {{height}} --steps 8 --cfg-scale 1.0"
            )
            notes.append(f"Detected 2D image stack: sd-cli + {sd_gguf.name}")
    elif probe_network and _probe_http("http://127.0.0.1:8188"):
        updates["GIN_COMFY_URL"] = "http://127.0.0.1:8188"
        notes.append("Detected running ComfyUI server on :8188")

    hy3d_dir = next(
        (d for d in (home / "Hunyuan3D-2.1", root / "Hunyuan3D-2.1") if (d / "hy3dshape").is_dir()),
        None,
    )
    if hy3d_dir is not None:
        torch_py = None
        for cand_py in (
            home / "ooo" / "bin" / "python",
            hy3d_dir / ".venv" / "bin" / "python",
            home / ".venvs" / "hunyuan3d" / "bin" / "python",
        ):
            if cand_py.is_file():
                torch_py = cand_py
                break
        if torch_py is not None:
            cli_3d = root / "scripts" / "hunyuan3d_cli.py"
            updates["GIN_3D_REPO_DIR"] = str(hy3d_dir)
            updates["GIN_3D_CMD"] = f"{torch_py} {cli_3d} --image {{image}} --out {{out}} --prompt {{prompt}}"
            notes.append(f"Detected 3D AI stack: Hunyuan3D-2.1 ({torch_py.parent.parent.name})")

    piper_bin = _find_binary("piper", (home / ".venvs" / "piper" / "bin" / "piper",))
    if piper_bin:
        voice_onnx = next(
            (p for r in (home / ".local" / "share" / "piper-voices", home / ".local" / "share" / "piper", home / "piper") if r.is_dir() for p in r.rglob("*.onnx")),
            None,
        )
        if voice_onnx is not None:
            updates["GIN_VOICE_MODE"] = "auto"
            updates["GIN_PIPER_MODEL"] = str(voice_onnx.resolve())
            notes.append(f"Detected Piper voice: {voice_onnx.name}")

    whisper_bin = _find_binary("whisper-cli", (home / "whisper.cpp" / "build" / "bin" / "whisper-cli",))
    if whisper_bin:
        w_model = next(
            (p for r in (home / ".cache" / "whisper", home / ".local" / "share" / "whisper", home / "whisper.cpp" / "models") if r.is_dir() for p in r.glob("ggml-*.bin")),
            None,
        )
        if w_model is not None:
            updates["GIN_WHISPER_MODEL"] = str(w_model.resolve())
            notes.append(f"Detected Whisper STT model: {w_model.name}")

    import shutil as _shutil
    from engine.remote import is_termux as _is_termux

    if _is_termux() and _shutil.which("termux-microphone-record"):
        updates.setdefault("GIN_TERMUX_STT", "mic")
        if _shutil.which("ffmpeg"):
            notes.append("Termux mic pipeline ready (GIN_TERMUX_STT=mic)")
        else:
            notes.append("Termux mic found, install ffmpeg for /voice: pkg install ffmpeg")

    return updates, notes


def run_auto_setup(
    env_path: Path,
    example_path: Path,
    *,
    refresh: bool = False,
    probe_network: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Copy .env.example if missing and populate unconfigured discovered stack entries."""
    if not env_path.is_file():
        if example_path.is_file():
            shutil.copy2(example_path, env_path)
            print(f"Created {env_path} from {example_path.name}.")
        else:
            env_path.write_text("", encoding="utf-8")

    raw = env_path.read_text(encoding="utf-8", errors="replace")
    cur = parse_env_values(raw)
    discovered, notes = discover_local_stack(probe_network=probe_network)

    # Never overwrite already-configured user settings (or equivalent legacy aliases) unless --refresh.
    alias_groups = {
        "GIN_LLM_URL": ("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL"),
        "GIN_LLM_CMD": ("GIN_LLM_CMD", "GIN_LLAMA_CMD"),
        "GIN_LLM_CTX": ("GIN_LLM_CTX", "GIN_LLAMA_CTX"),
        "GIN_VISION_PROJECTOR": ("GIN_VISION_PROJECTOR", "GIN_MMPROJ"),
        "GIN_VISION_NO_OFFLOAD": ("GIN_VISION_NO_OFFLOAD", "GIN_MMPROJ_NO_OFFLOAD"),
        "GIN_COMPUTE_MODE": ("GIN_COMPUTE_MODE", "GIN_PREFER_DEVICE"),
        "GIN_IMG_CMD": ("GIN_IMG_CMD", "GIN_SD_CMD"),
        "GIN_3D_REPO_DIR": ("GIN_3D_REPO_DIR", "GIN_HUNYUAN3D_DIR"),
    }
    to_apply: dict[str, str] = {}
    for k, v in discovered.items():
        aliases = alias_groups.get(k, (k,))
        if refresh or not any(cur.get(ak) for ak in aliases):
            to_apply[k] = v

    if to_apply:
        env_path.write_text(upsert_env_text(raw, to_apply), encoding="utf-8")
    return to_apply, notes


def _ask(label: str, default: str) -> str:
    prompt = f"  {label} [{default}]: " if default else f"  {label}: "
    raw = input(prompt).strip()
    return raw if raw else default


def run_wizard(
    env_path: Path,
    example_path: Path,
    *,
    configure: bool = False,
    defaults: bool = False,
    auto: bool = False,
    refresh: bool = False,
) -> None:
    if auto and not configure and not defaults:
        applied, notes = run_auto_setup(env_path, example_path, refresh=refresh)
        if notes:
            print("Auto-detected stack:")
            for n in notes:
                print(f"  - {n}")
        if applied:
            print(f"Configured {len(applied)} setting(s) in {env_path}.")
        else:
            print(f"Existing configuration in {env_path} already covers detected stack.")
        return

    created = False
    if not env_path.is_file():
        if example_path.is_file():
            shutil.copy2(example_path, env_path)
            created = True
            print(f"Created {env_path} from {example_path.name}.")
        else:
            env_path.write_text("", encoding="utf-8")
            created = True

    if defaults or (not configure and not created) or (not configure and not sys.stdin.isatty()):
        if not created:
            print("Keeping existing .env untouched (pass --configure or --auto to update).")
        return

    if not sys.stdin.isatty():
        print("Non-interactive terminal; leaving .env unchanged.")
        return

    if created and not configure:
        ans = input("Run interactive wizard [w], auto-detect [A], or keep defaults [d]? [A/w/d]: ").strip().lower()
        if ans == "d":
            print("Using defaults from .env.example.")
            return
        if ans in ("", "a", "auto"):
            applied, notes = run_auto_setup(env_path, example_path, refresh=False)
            for n in notes:
                print(f"  - {n}")
            if applied:
                print(f"Configured {len(applied)} setting(s) in {env_path}.")
            return

    current_raw = env_path.read_text(encoding="utf-8", errors="replace")
    cur = parse_env_values(current_raw)

    print("\n--- Prometheus / gintools Setup Wizard (press Enter to keep [default]) ---")
    agent_name = _ask("Agent name", cur.get("GIN_AGENT_NAME", "prometheus"))
    prompt_lbl = _ask("Prompt label", cur.get("GIN_PROMPT", "gin"))
    autonomy = _ask("Default autonomy (cautious/autonomous/unleashed)", cur.get("GIN_DEFAULT_AUTONOMY", "cautious")).lower()
    if autonomy not in ("cautious", "autonomous", "unleashed"):
        autonomy = "cautious"

    srv_url = _ask(
        "Local server URL (e.g. :8080 llama-server, :11434 Ollama, :1234 LM Studio)",
        cur.get("GIN_LLM_URL") or cur.get("GIN_LLAMA_SERVER_URL", "http://127.0.0.1:8080"),
    )
    llama_cmd = _ask(
        "Managed llama-server command (blank = adopt running server URL)",
        cur.get("GIN_LLM_CMD") or cur.get("GIN_LLAMA_CMD", ""),
    )
    ctx_val = _ask("Context length (GIN_LLM_CTX)", cur.get("GIN_LLM_CTX") or cur.get("GIN_LLAMA_CTX", "8192"))
    prefer_dev = _ask(
        "Compute/VRAM mode (default/gpu/balanced/cpu/cpu-only)",
        cur.get("GIN_COMPUTE_MODE") or cur.get("GIN_PREFER_DEVICE", "default"),
    ).lower()
    if prefer_dev not in ("default", "gpu", "balanced", "cpu", "cpu-only"):
        prefer_dev = "default"
    spec_mode = _ask(
        "Speculative n-gram decoding (default/ngram/ngram-strict/off)",
        cur.get("GIN_SPEC_MODE", "default"),
    ).lower()
    if spec_mode not in ("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off"):
        spec_mode = "default"
    auto_test = _ask(
        "Run affected unit tests automatically after edits (0/1)",
        cur.get("GIN_AUTO_TEST", "0"),
    ).lower()
    auto_test_val = "1" if auto_test in ("1", "y", "yes", "true", "on") else "0"
    max_subturns = _ask("Max subturns per step", cur.get("GIN_MAX_SUBTURNS", "10"))
    tor_mode = _ask("Tor routing mode (auto/required/off)", cur.get("GIN_WEB_TOR", "auto")).lower()
    if tor_mode not in ("auto", "required", "off"):
        tor_mode = "auto"
    persona = _ask("Optional custom system persona instruction", cur.get("GIN_PERSONA", ""))

    updates: dict[str, str] = {
        "GIN_AGENT_NAME": agent_name,
        "GIN_PROMPT": prompt_lbl,
        "GIN_DEFAULT_AUTONOMY": autonomy,
        "GIN_LLM_URL": srv_url,
        "GIN_LLM_CTX": ctx_val,
        "GIN_COMPUTE_MODE": prefer_dev,
        "GIN_SPEC_MODE": spec_mode,
        "GIN_AUTO_TEST": auto_test_val,
        "GIN_MAX_SUBTURNS": max_subturns,
        "GIN_WEB_TOR": tor_mode,
    }
    if llama_cmd:
        updates["GIN_LLM_CMD"] = llama_cmd
    if persona:
        updates["GIN_PERSONA"] = persona

    env_path.write_text(upsert_env_text(current_raw, updates), encoding="utf-8")
    print(f"Saved configuration to {env_path}. Run `gin --doctor` to verify setup.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize or configure .env for gintools / prometheus")
    parser.add_argument("--configure", action="store_true", help="Run interactive configuration wizard")
    parser.add_argument("--defaults", action="store_true", help="Copy defaults silently without prompting")
    parser.add_argument("--auto", action="store_true", help="Auto-detect local servers, GGUFs, sd-cli, Hunyuan3D, piper")
    parser.add_argument("--refresh", action="store_true", help="With --auto, overwrite existing discovered keys")
    parser.add_argument("--env", default=str(ROOT_DIR / ".env"), help="Target .env file path")
    parser.add_argument("--example", default=str(ROOT_DIR / ".env.example"), help="Template .env.example path")
    args = parser.parse_args(argv)
    run_wizard(
        Path(args.env),
        Path(args.example),
        configure=args.configure,
        defaults=args.defaults,
        auto=args.auto,
        refresh=args.refresh,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
