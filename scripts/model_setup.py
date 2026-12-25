#!/usr/bin/env python3
"""Zero-friction hardware-matched model selector, resumable GGUF downloader, and .env configurator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import BASE_DIR
from engine.hardware import AutoModelProfile, compute_n_cpu_moe, select_auto_model_profile
from engine.remote import open_remote_request, verify_vpn_guard
from scripts.init_env import _find_binary, upsert_env_text

_SPLIT_RE = re.compile(r"^(.+?)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)


def _match_quant_group(gguf_paths: list[str], preferred_quants: tuple[str, ...]) -> list[str]:
    """Select exact single or multi-shard `.gguf` file paths matching the highest-priority quant."""
    for quant in (*preferred_quants, "MXFP4_MOE", "Q4_K_M", "IQ4_XS", "Q4_K_S", "Q4_0", "Q8_0"):
        q_low = quant.lower()
        matches = [p for p in gguf_paths if q_low in Path(p).name.lower()]
        if not matches:
            continue
        singles = [p for p in matches if not _SPLIT_RE.match(Path(p).name)]
        if singles:
            return [sorted(singles, key=len)[0]]
        # Multi-shard group: group by stem prefix before -00001-of-0000N.gguf
        groups: dict[str, list[str]] = {}
        for p in sorted(matches):
            m = _SPLIT_RE.match(Path(p).name)
            if m:
                groups.setdefault(m.group(1), []).append(p)
        if groups:
            first_key = sorted(groups)[0]
            return sorted(groups[first_key])
    singles_any = [p for p in gguf_paths if not _SPLIT_RE.match(Path(p).name)]
    return [singles_any[0]] if singles_any else ([sorted(gguf_paths)[0]] if gguf_paths else [])


def _effective_require_vpn(require_vpn: str | None = None) -> str:
    raw = os.environ.get("GIN_REQUIRE_VPN", "") if require_vpn is None else require_vpn
    return (raw or "off").strip().lower() or "off"


def resolve_hf_gguf_files(
    repo_id: str,
    preferred_quants: tuple[str, ...] = ("Q4_K_M", "IQ4_XS"),
    *,
    timeout: float = 15.0,
    require_vpn: str | None = None,
) -> list[str]:
    """Query HuggingFace model metadata and resolve exact downloadable `.gguf` filename(s)."""
    eff_vpn = _effective_require_vpn(require_vpn)
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "gintools/2.0", "Accept": "application/json"})
    if eff_vpn != "off":
        ok_vpn, vpn_reason = verify_vpn_guard(eff_vpn)
        if not ok_vpn:
            raise RuntimeError(f"blocked by vpn-guard ({eff_vpn}): {vpn_reason}")
        opener = open_remote_request(req, timeout=timeout, require_vpn=eff_vpn)
    else:
        opener = urllib.request.urlopen(req, timeout=timeout)
    with opener as resp:
        meta = json.loads(resp.read().decode("utf-8", errors="replace"))
    siblings = meta.get("siblings") or []
    ggufs = [
        str(s.get("rfilename") or "").strip()
        for s in siblings
        if isinstance(s, dict) and str(s.get("rfilename") or "").lower().endswith(".gguf")
    ]
    ggufs = [g for g in ggufs if "mmproj" not in g.lower()]
    if not ggufs:
        raise RuntimeError(f"no .gguf files found in {repo_id}")
    chosen = _match_quant_group(ggufs, preferred_quants)
    if not chosen:
        raise RuntimeError(f"no compatible quant found in {repo_id}")
    return chosen


def _is_valid_gguf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def download_hf_files(
    repo_id: str,
    rel_paths: list[str],
    dest_dir: Path,
    *,
    require_vpn: str | None = None,
    log_fn=print,
) -> Path:
    """Download single or sharded GGUF files cleanly with resume support; returns primary shard 1 path."""
    eff_vpn = _effective_require_vpn(require_vpn)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path] = []
    curl_bin = shutil.which("curl")
    tor_proxy = (os.environ.get("GIN_WEB_PROXY", "").strip() or "socks5h://127.0.0.1:9050") if eff_vpn == "tor" else ""
    for rel in rel_paths:
        target = dest_dir / Path(rel).name
        if _is_valid_gguf(target):
            log_fn(f"  [models] already cached: {target.name}")
            local_paths.append(target)
            continue
        if eff_vpn != "off":
            ok_vpn, vpn_reason = verify_vpn_guard(eff_vpn)
            if not ok_vpn:
                raise RuntimeError(f"blocked by vpn-guard ({eff_vpn}): {vpn_reason}")
        url = f"https://huggingface.co/{repo_id}/resolve/main/{rel}"
        tmp = target.with_suffix(".gguf.part")
        log_fn(f"  [models] downloading {target.name} from {repo_id} ...")
        downloaded = False
        if curl_bin:
            cmd = [curl_bin, "-fL", "-C", "-", "--connect-timeout", "20", "--retry", "3", "--progress-bar"]
            if tor_proxy:
                cmd.extend(["--proxy", tor_proxy])
            cmd.extend(["-o", str(tmp), url])
            proc = subprocess.run(cmd, check=False)
            if proc.returncode == 0 and tmp.is_file() and _is_valid_gguf(tmp):
                tmp.replace(target)
                downloaded = True
            elif tor_proxy:
                tmp.unlink(missing_ok=True)
                raise RuntimeError("Tor-proxied curl download failed — refusing clearnet fallback")
        elif tor_proxy:
            raise RuntimeError("curl missing with require_vpn=tor — refusing clearnet download")
        if not downloaded:
            req = urllib.request.Request(url, headers={"User-Agent": "gintools/2.0"})
            opener = (
                open_remote_request(req, timeout=300, require_vpn=eff_vpn)
                if eff_vpn != "off"
                else urllib.request.urlopen(req, timeout=300)
            )
            with opener as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            if not _is_valid_gguf(tmp):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"downloaded file invalid GGUF: {target.name}")
            tmp.replace(target)
        local_paths.append(target)
    return sorted(local_paths, key=lambda p: p.name)[0]


def build_env_updates_for_model(model_path: Path, profile: AutoModelProfile) -> dict[str, str]:
    """Build clean `.env` runtime variables wired to `model_path` and detected llama-server."""
    home = Path.home()
    llama_bin = _find_binary(
        "llama-server",
        (
            home / "dev" / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe",
        ),
    )
    ngl = "0" if profile.prefer_device == "cpu-only" else "99"
    updates: dict[str, str] = {
        "GIN_LLM_URL": "http://127.0.0.1:8080",
        "GIN_LLM_CTX": str(profile.ctx_size),
        "GIN_COMPUTE_MODE": profile.prefer_device,
        "GIN_MODEL_BEST": str(model_path),
        "GIN_MODEL_BALANCED": str(model_path),
        "GIN_MODEL_FAST": str(model_path),
    }
    if llama_bin is not None:
        m_low = model_path.name.lower()
        uses_cache_fit = (
            profile.prefer_device != "cpu-only"
            and ("mistral-5-nano" in m_low or "mxfp4_moe" in m_low or profile.approx_gib >= 40.0)
        )
        if uses_cache_fit:
            base_argv = [
                str(llama_bin),
                "-m",
                str(model_path),
                "--no-mmproj",
                "--moe-cache-fit",
                "--fit-target",
                "5120",
                "--load-mode",
                "none",
                "-c",
                str(profile.ctx_size),
                "-np",
                "1",
                "--jinja",
                "--alias",
                "mistral-5-nano" if "mistral-5-nano" in m_low else model_path.stem,
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "--temp",
                "1.0",
                "--top-p",
                "1.0",
                "--min-p",
                "0.005",
            ]
        else:
            base_argv = [
                str(llama_bin),
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "-ngl",
                ngl,
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "-c",
                str(profile.ctx_size),
                "--jinja",
            ]
            n_cpu, _note = compute_n_cpu_moe(model_path, base_argv, prefer=profile.prefer_device)
            if n_cpu is not None and n_cpu > 0:
                base_argv.extend(["--n-cpu-moe", str(n_cpu)])
        updates["GIN_LLM_CMD"] = shlex.join(base_argv)
    return updates


def run_auto_model_setup(
    *,
    need: str = "uncensored",
    env_path: Path | None = None,
    models_dir: Path | None = None,
    dry_run: bool = False,
    require_vpn: str | None = None,
    log_fn=print,
) -> tuple[bool, str]:
    """Select hardware-matched model, download if missing, and configure `.env`."""
    prof = select_auto_model_profile(need=need)
    target_env = env_path or (BASE_DIR / ".env")
    target_dir = models_dir or (Path.home() / "models" / prof.repo_id.replace("/", "--"))

    log_fn(f"  [models] matched profile: {prof.repo_id} ({'/'.join(prof.preferred_quants[:2])}, ~{prof.approx_gib:.1f} GiB)")
    log_fn(f"  [models] rationale: {prof.reason}")
    if dry_run:
        return True, f"dry-run: {prof.repo_id} -> {target_dir}"

    try:
        rel_files = resolve_hf_gguf_files(prof.repo_id, prof.preferred_quants, require_vpn=require_vpn)
    except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, TimeoutError, ValueError) as exc:
        return False, f"failed to resolve {prof.repo_id} on HuggingFace: {exc}"

    try:
        primary_gguf = download_hf_files(prof.repo_id, rel_files, target_dir, require_vpn=require_vpn, log_fn=log_fn)
    except Exception as exc:
        return False, f"download error: {exc}"

    updates = build_env_updates_for_model(primary_gguf, prof)
    target_env.parent.mkdir(parents=True, exist_ok=True)
    raw = target_env.read_text(encoding="utf-8", errors="replace") if target_env.is_file() else ""
    target_env.write_text(upsert_env_text(raw, updates), encoding="utf-8")
    try:
        os.chmod(target_env, 0o600)
    except OSError:
        pass

    if "GIN_LLM_CMD" in updates:
        return True, f"ready: {primary_gguf.name} wired into {target_env}"
    return True, (
        f"downloaded {primary_gguf} into {target_dir} (install llama.cpp `llama-server` or load it in Ollama/LM Studio, then run `gin --setup`)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auto-select, download, and configure best local GGUF for this hardware")
    parser.add_argument("--need", default="uncensored", choices=("coding", "uncensored", "general"), help="Workload preference")
    parser.add_argument("--dry-run", action="store_true", help="Only print selected profile without downloading")
    parser.add_argument("--require-vpn", default=None, help="Override GIN_REQUIRE_VPN guard (off|tor|mullvad|any)")
    args = parser.parse_args(argv)
    ok, msg = run_auto_model_setup(need=args.need, dry_run=args.dry_run, require_vpn=args.require_vpn)
    print(f"  [{'✓' if ok else '✗'}] {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
