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
from engine.hardware import (
    AutoModelProfile,
    alias_for_gguf,
    compute_n_cpu_moe,
    match_local_gguf_for_repo,
    read_gguf_layout,
    scan_local_llm_ggufs,
    select_auto_model_profile,
)
from engine.remote import open_remote_request, verify_vpn_guard
from scripts.init_env import _find_binary, parse_env_values, upsert_env_text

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


def build_env_updates_for_model(
    model_path: Path,
    profile: AutoModelProfile,
    *,
    tiers: tuple[str, ...] = ("xs", "caveman", "xl"),
) -> dict[str, str]:
    """Build clean `.env` runtime variables wired to `model_path` and detected llama-server."""
    home = Path.home()
    llama_bin = _find_binary(
        "llama-server",
        (
            home / "dev" / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "llama-server",
            home / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe",
        ),
        prefer_extra_first=True,
    )
    ngl = "0" if profile.prefer_device == "cpu-only" else "99"
    tier_env_map = {
        "xs": "GIN_MODEL_FAST",
        "caveman": "GIN_MODEL_BALANCED",
        "xl": "GIN_MODEL_BEST",
    }
    updates: dict[str, str] = {}
    all_tiers = set(tiers) >= {"xs", "caveman", "xl"}
    if all_tiers:
        updates.update(
            {
                "GIN_LLM_URL": "http://127.0.0.1:8080",
                "GIN_LLM_CTX": str(profile.ctx_size),
                "GIN_COMPUTE_MODE": profile.prefer_device,
            }
        )
    for t in tiers:
        k = tier_env_map.get(t)
        if k:
            updates[k] = str(model_path)

    if llama_bin is not None:
        m_low = model_path.name.lower()
        total_b, _layers = read_gguf_layout(model_path)
        uses_cache_fit = profile.prefer_device != "cpu-only" and (
            "mistral-5-nano" in m_low
            or "mxfp4_moe" in m_low
            or total_b >= 35 * 1024**3
            or (total_b == 0 and profile.approx_gib >= 40.0)
        )
        alias = alias_for_gguf(model_path)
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
                alias,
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
                "--alias",
                alias,
            ]
            n_cpu, _note = compute_n_cpu_moe(model_path, base_argv, prefer=profile.prefer_device)
            if n_cpu is not None and n_cpu > 0:
                base_argv.extend(["--n-cpu-moe", str(n_cpu)])
        cmd_str = shlex.join(base_argv)
        if all_tiers:
            updates["GIN_LLM_CMD"] = cmd_str
        else:
            for t in tiers:
                updates[f"GIN_LLM_CMD_{t.upper()}"] = cmd_str
    return updates


def write_synced_env_updates(env_path: Path, updates: dict[str, str]) -> dict[str, str]:
    """Write `updates` into `env_path` while syncing any pre-existing legacy GIN_LLAMA_* keys."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    raw = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else ""
    cur = parse_env_values(raw)
    synced = dict(updates)
    legacy_mirrors = {
        "GIN_LLM_URL": "GIN_LLAMA_SERVER_URL",
        "GIN_LLM_CTX": "GIN_LLAMA_CTX",
        "GIN_LLM_CMD": "GIN_LLAMA_CMD",
        "GIN_LLM_CMD_XS": "GIN_LLAMA_CMD_XS",
        "GIN_LLM_CMD_CAVEMAN": "GIN_LLAMA_CMD_CAVEMAN",
        "GIN_LLM_CMD_XL": "GIN_LLAMA_CMD_XL",
        "GIN_COMPUTE_MODE": "GIN_PREFER_DEVICE",
    }
    for src_k, legacy_k in legacy_mirrors.items():
        if src_k in synced and legacy_k in cur:
            synced[legacy_k] = synced[src_k]
    env_path.write_text(upsert_env_text(raw, synced), encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    return synced


def link_local_model_to_env(
    model_path: Path,
    *,
    tiers: tuple[str, ...] = ("xs", "caveman", "xl"),
    env_path: Path | None = None,
    prefer_device: str | None = None,
    ctx_size: int = 32768,
) -> dict[str, str]:
    """Configure `.env` (and legacy aliases if present) to use an existing local GGUF for `tiers`."""
    total_b, _ = read_gguf_layout(model_path)
    approx_gib = (total_b / (1024.0 ** 3)) if total_b > 0 else 8.0
    m_low = model_path.name.lower()
    if prefer_device:
        eff_dev = prefer_device
    elif "mistral-5-nano" in m_low or "mxfp4_moe" in m_low or approx_gib >= 18.0:
        eff_dev = "balanced"
    else:
        eff_dev = "gpu"
    prof = AutoModelProfile(
        tier_class="linked",
        need="uncensored" if any(k in m_low for k in ("mistral-5-nano", "heretic", "uncensored", "abliterated")) else "coding",
        repo_id=model_path.stem,
        preferred_quants=(),
        ctx_size=int(ctx_size),
        prefer_device=eff_dev,
        approx_gib=approx_gib,
        remote_lane="coding",
        reason=f"linked local model {model_path.name}",
    )
    updates = build_env_updates_for_model(model_path, prof, tiers=tiers)
    target_env = env_path or (BASE_DIR / ".env")
    # Preserve an explicit `--device <dev>` (e.g. ROCm0) from existing GIN_LLM_CMD/GIN_LLAMA_CMD if present.
    if target_env.is_file():
        cur = parse_env_values(target_env.read_text(encoding="utf-8", errors="replace"))
        prev_cmd = cur.get("GIN_LLM_CMD") or cur.get("GIN_LLAMA_CMD") or ""
        try:
            prev_argv = shlex.split(prev_cmd) if prev_cmd else []
        except ValueError:
            prev_argv = []
        if "--device" in prev_argv:
            d_idx = prev_argv.index("--device")
            if d_idx + 1 < len(prev_argv) and prev_argv[d_idx + 1].strip():
                dev_val = prev_argv[d_idx + 1].strip()
                for ck in ("GIN_LLM_CMD", *(f"GIN_LLM_CMD_{t.upper()}" for t in tiers)):
                    if ck in updates and "--device" not in updates[ck]:
                        argv = shlex.split(updates[ck])
                        argv.extend(["--device", dev_val])
                        updates[ck] = shlex.join(argv)
    return write_synced_env_updates(target_env, updates)


def run_auto_model_setup(
    *,
    need: str = "uncensored",
    env_path: Path | None = None,
    models_dir: Path | None = None,
    dry_run: bool = False,
    require_vpn: str | None = None,
    log_fn=print,
) -> tuple[bool, str]:
    """Select hardware-matched model, reuse existing local GGUF or download if missing, and configure `.env`."""
    prof = select_auto_model_profile(need=need)
    target_env = env_path or (BASE_DIR / ".env")
    target_dir = models_dir or (Path.home() / "models" / prof.repo_id.replace("/", "--"))
    scan_roots = (
        (models_dir,)
        if models_dir is not None
        else (Path.home() / ".cache" / "huggingface" / "hub", Path.home() / "models", Path.home() / "Downloads")
    )
    local_ggufs = scan_local_llm_ggufs(scan_roots)
    matched_local = match_local_gguf_for_repo(
        local_ggufs,
        prof.repo_id,
        allow_existing_flagship=(models_dir is None),
    )

    log_fn(f"  [models] matched profile: {prof.repo_id} ({'/'.join(prof.preferred_quants[:2])}, ~{prof.approx_gib:.1f} GiB)")
    log_fn(f"  [models] rationale: {prof.reason}")
    if matched_local is not None:
        log_fn(f"  [models] found existing local GGUF: {matched_local.path} ({matched_local.total_gib:.1f} GiB)")
    if dry_run:
        if matched_local is not None:
            return True, f"dry-run: link existing {matched_local.path}"
        return True, f"dry-run: {prof.repo_id} -> {target_dir}"

    if matched_local is not None:
        updates = link_local_model_to_env(matched_local.path, env_path=target_env, ctx_size=prof.ctx_size)
        if "GIN_LLM_CMD" in updates:
            return True, f"ready: linked existing {matched_local.path.name} into {target_env}"
        return True, (
            f"linked {matched_local.path} into {target_env} (install llama.cpp `llama-server` or load it externally, then run `gin --doctor`)"
        )

    try:
        rel_files = resolve_hf_gguf_files(prof.repo_id, prof.preferred_quants, require_vpn=require_vpn)
    except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, TimeoutError, ValueError) as exc:
        return False, f"failed to resolve {prof.repo_id} on HuggingFace: {exc}"

    try:
        primary_gguf = download_hf_files(prof.repo_id, rel_files, target_dir, require_vpn=require_vpn, log_fn=log_fn)
    except Exception as exc:
        return False, f"download error: {exc}"

    updates = build_env_updates_for_model(primary_gguf, prof)
    write_synced_env_updates(target_env, updates)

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
