"""Linux AMDGPU + Ryzen CPU power profile inspection and streamlined `/power` control."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from core.state import BASE_DIR

VALID_POWER_MODES: tuple[str, ...] = ("eco", "overnight", "auto")
_POWER_MODE_ALIASES: dict[str, str] = {
    "eco": "eco",
    "balanced": "eco",
    "sweetspot": "eco",
    "overnight": "overnight",
    "night": "overnight",
    "low": "overnight",
    "auto": "auto",
    "stock": "auto",
    "reset": "auto",
    "default": "auto",
}
DEFAULT_POWER_SCRIPT = BASE_DIR / "scripts" / "power_tune.sh"


@dataclass(frozen=True)
class PowerSnapshot:
    """Live Linux GPU/CPU power and thermal telemetry read from sysfs."""

    gpu_present: bool = False
    gpu_cap_w: int | None = None
    gpu_min_w: int | None = None
    gpu_default_w: int | None = None
    gpu_max_w: int | None = None
    gpu_avg_w: int | None = None
    gpu_temp_edge_c: int | None = None
    gpu_temp_junc_c: int | None = None
    gpu_temp_mem_c: int | None = None
    gpu_dpm: str = ""
    gpu_profile: str = ""
    cpu_governor: str = ""
    cpu_epp: str = ""
    cpu_boost: bool | None = None


def normalize_power_mode(raw: str) -> str:
    """Normalize `/power` mode aliases into `eco`, `overnight`, or `auto`."""
    cleaned = (raw or "").strip().lower()
    if cleaned in _POWER_MODE_ALIASES:
        return _POWER_MODE_ALIASES[cleaned]
    raise ValueError(f"Unknown power mode '{raw}' (valid: eco, overnight, auto, status, persist)")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_watts(path: Path) -> int | None:
    raw = _read_text(path)
    if not raw:
        return None
    try:
        return int(round(int(raw) / 1_000_000))
    except ValueError:
        return None


def _read_temp_c(path: Path) -> int | None:
    raw = _read_text(path)
    if not raw:
        return None
    try:
        return int(round(int(raw) / 1_000))
    except ValueError:
        return None


def _find_amdgpu_dirs(drm_root: Path) -> tuple[Path | None, Path | None]:
    if not drm_root.is_dir():
        return None, None
    for card_dev in sorted(drm_root.glob("card*/device")):
        hwmon_root = card_dev / "hwmon"
        if not hwmon_root.is_dir():
            continue
        for hm in sorted(hwmon_root.glob("hwmon*")):
            if _read_text(hm / "name") == "amdgpu" and (hm / "power1_cap").exists():
                return card_dev, hm
    return None, None


def read_power_snapshot(
    *,
    drm_root: str | os.PathLike[str] = "/sys/class/drm",
    cpu_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
) -> PowerSnapshot | None:
    """Read live Linux AMDGPU + cpufreq power state, returning None if unsupported."""
    card_dev, hwmon = _find_amdgpu_dirs(Path(drm_root))
    cpu0 = Path(cpu_root) / "cpu0" / "cpufreq"
    gov = _read_text(cpu0 / "scaling_governor")
    epp = _read_text(cpu0 / "energy_performance_preference")
    boost_raw = _read_text(Path(cpu_root) / "cpufreq" / "boost")
    cpu_boost: bool | None = None
    if boost_raw in ("0", "1"):
        cpu_boost = boost_raw == "1"

    if card_dev is None and not gov and not epp:
        return None

    gpu_profile = ""
    if card_dev is not None:
        raw_prof = _read_text(card_dev / "pp_power_profile_mode")
        for ln in raw_prof.splitlines():
            if "*" in ln:
                gpu_profile = " ".join(ln.split()).replace("*:", "").replace("*", "").strip()
                break

    return PowerSnapshot(
        gpu_present=card_dev is not None and hwmon is not None,
        gpu_cap_w=_read_watts(hwmon / "power1_cap") if hwmon is not None else None,
        gpu_min_w=_read_watts(hwmon / "power1_cap_min") if hwmon is not None else None,
        gpu_default_w=_read_watts(hwmon / "power1_cap_default") if hwmon is not None else None,
        gpu_max_w=_read_watts(hwmon / "power1_cap_max") if hwmon is not None else None,
        gpu_avg_w=_read_watts(hwmon / "power1_average") if hwmon is not None else None,
        gpu_temp_edge_c=_read_temp_c(hwmon / "temp1_input") if hwmon is not None else None,
        gpu_temp_junc_c=_read_temp_c(hwmon / "temp2_input") if hwmon is not None else None,
        gpu_temp_mem_c=_read_temp_c(hwmon / "temp3_input") if hwmon is not None else None,
        gpu_dpm=_read_text(card_dev / "power_dpm_force_performance_level") if card_dev is not None else "",
        gpu_profile=gpu_profile,
        cpu_governor=gov,
        cpu_epp=epp,
        cpu_boost=cpu_boost,
    )


def format_power_compact(snap: PowerSnapshot | None) -> str:
    """Format one compact single-line telemetry string for `--doctor`."""
    if snap is None:
        return "unavailable (non-Linux or sysfs hidden)"
    parts: list[str] = []
    if snap.gpu_present:
        cap = f"{snap.gpu_cap_w}W cap" if snap.gpu_cap_w is not None else "GPU"
        bits = []
        if snap.gpu_avg_w is not None:
            bits.append(f"{snap.gpu_avg_w}W avg")
        if snap.gpu_temp_edge_c is not None:
            bits.append(f"{snap.gpu_temp_edge_c}C")
        if snap.gpu_profile:
            bits.append(snap.gpu_profile)
        parts.append(f"GPU {cap}" + (f" ({', '.join(bits)})" if bits else ""))
    if snap.cpu_epp or snap.cpu_governor:
        c_lbl = snap.cpu_epp or snap.cpu_governor
        b_lbl = f" boost={'on' if snap.cpu_boost else 'off'}" if snap.cpu_boost is not None else ""
        parts.append(f"CPU {c_lbl}{b_lbl}")
    return " | ".join(parts) or "unavailable"


def format_power_detail(snap: PowerSnapshot | None) -> list[str]:
    """Format readable `/power status` report lines."""
    if snap is None:
        return [
            "  [power] Linux AMDGPU / amd-pstate-epp sysfs not detected.",
            "  [power] Tip: set GPU/CPU caps via `scripts/power_tune.sh` on an AMDGPU + Ryzen host.",
        ]
    lines: list[str] = []
    if snap.gpu_present:
        cap_s = f"{snap.gpu_cap_w}W" if snap.gpu_cap_w is not None else "-"
        rng = (
            f" (min={snap.gpu_min_w}W, default={snap.gpu_default_w}W, max={snap.gpu_max_w}W)"
            if snap.gpu_min_w is not None and snap.gpu_default_w is not None
            else ""
        )
        avg_s = f"{snap.gpu_avg_w}W" if snap.gpu_avg_w is not None else "-"
        temps = "/".join(
            f"{lbl}={val}C"
            for lbl, val in (
                ("edge", snap.gpu_temp_edge_c),
                ("junc", snap.gpu_temp_junc_c),
                ("mem", snap.gpu_temp_mem_c),
            )
            if val is not None
        )
        prof = f" | dpm={snap.gpu_dpm or '-'} ({snap.gpu_profile or '-'})"
        lines.append(f"  [power] GPU : cap={cap_s}{rng} | live={avg_s}" + (f" | {temps}" if temps else "") + prof)
    if snap.cpu_governor or snap.cpu_epp:
        b_txt = "on" if snap.cpu_boost is True else ("off" if snap.cpu_boost is False else "-")
        lines.append(
            f"  [power] CPU : gov={snap.cpu_governor or '-'} | epp={snap.cpu_epp or '-'} | boost={b_txt}"
        )
    lines.append("  [power] Switch: /power eco (212W + balance_power) | /power overnight (min watts) | /power auto | /power persist")
    return lines


def build_systemd_service_snippet(
    mode: str = "eco",
    *,
    script_path: Path | None = None,
) -> tuple[str, str]:
    """Build systemd `oneshot` unit text and 1-line install command for boot persistence."""
    norm = normalize_power_mode(mode)
    target = (script_path or DEFAULT_POWER_SCRIPT).resolve()
    import shlex

    lines = [
        "[Unit]",
        f"Description=Prometheus Linux GPU/CPU power sweet-spot ({norm})",
        "After=multi-user.target",
        "",
        "[Service]",
        "Type=oneshot",
        f"ExecStart={target} {norm}",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
    ]
    unit = "\n".join(lines) + "\n"
    quoted_lines = " ".join(shlex.quote(ln) for ln in lines)
    install_cmd = (
        f"printf '%s\\n' {quoted_lines} | sudo tee /etc/systemd/system/prometheus-power.service >/dev/null "
        "&& sudo systemctl enable --now prometheus-power.service"
    )
    return unit, install_cmd


def apply_power_profile(
    mode: str,
    *,
    script_path: Path | None = None,
    async_term: Any = None,
    interactive: bool | None = None,
    runner: Callable[..., Any] = subprocess.run,
    euid_fn: Callable[[], int] = os.geteuid,
) -> tuple[bool, str]:
    """Apply `eco`, `overnight`, or `auto` via `scripts/power_tune.sh`, suspending cbreak if prompting sudo."""
    norm = normalize_power_mode(mode)
    script = (script_path or DEFAULT_POWER_SCRIPT).resolve()
    if not script.is_file():
        return False, f"power helper missing: {script}"

    is_root = int(euid_fn()) == 0
    if interactive is None:
        try:
            eff_tty = bool(sys.stdin is not None and sys.stdin.isatty() and sys.stdout is not None and sys.stdout.isatty())
        except Exception:
            eff_tty = False
    else:
        eff_tty = bool(interactive)

    if is_root:
        cmd = [str(script), norm]
    elif eff_tty:
        cmd = ["sudo", str(script), norm]
    else:
        cmd = ["sudo", "-n", str(script), norm]

    term_active = bool(async_term is not None and getattr(async_term, "_active", False) and eff_tty)
    if term_active:
        async_term.restore()
    try:
        proc = runner(cmd, check=False, capture_output=(not eff_tty), text=True)
    except OSError as exc:
        return False, f"failed to run power helper: {exc}"
    finally:
        if term_active:
            async_term.enter()
            async_term.redraw_prompt()

    rc = int(getattr(proc, "returncode", 1))
    if rc == 0:
        return True, f"applied power profile '{norm}'"
    if not eff_tty and not is_root:
        return False, f"needs sudo — run in terminal: sudo {script} {norm}"
    err_detail = str(getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()
    return False, f"power switch failed (exit {rc})" + (f": {err_detail}" if err_detail else "")
