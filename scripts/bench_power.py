#!/usr/bin/env python3
"""Benchmark prometheus + llama-server speed, VRAM, and GPU/CPU wattage across /prefer modes."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import ReplSession  # noqa: E402
from core.state import AgentState  # noqa: E402
from engine.adapters import load_dotenv  # noqa: E402
from engine.hardware import detect_vram  # noqa: E402
from engine.server import DEFAULT_LOG_PATH  # noqa: E402

_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second"
)
_EVAL_RE = re.compile(
    r"\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second"
)
_DRAFT_RE = re.compile(r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\)")
_GINTOOLS_RE = re.compile(r"^\[gintools\]\s+(.+)$", re.MULTILINE)

DEFAULT_PROMPTS: dict[str, str] = {
    "prose": "Write a concise 250-word technical explanation of how copy-on-write filesystems work. Do not use any tools.",
    "repeat": (
        "Repeat the exact following configuration block 6 times verbatim, changing only item_id 1..6. "
        "Do not use any tools:\n"
        "item_id=1 host=127.0.0.1 port=8080 mode=ngram-mod n_match=16 n_min=32 n_max=64 buffer=q8_0 status=healthy"
    ),
}


@dataclass(frozen=True, slots=True)
class PowerSensors:
    gpu_power_path: Path | None = None
    nvidia_smi: str | None = None
    rapl_energy_path: Path | None = None


@dataclass(frozen=True, slots=True)
class PowerSummary:
    samples: int
    duration_s: float
    gpu_mean_w: float | None
    gpu_peak_w: float | None
    gpu_joules: float | None
    cpu_mean_w: float | None
    cpu_joules: float | None


@dataclass(frozen=True, slots=True)
class BenchRecord:
    mode: str
    workload: str
    tier: str
    spec: str
    wall_s: float
    prompt_tokens: int
    prompt_tps: float
    eval_tokens: int
    eval_tps: float
    draft_acceptance: float | None
    vram_used_gib: float | None
    gtt_used_gib: float | None
    gpu_mean_w: float | None
    gpu_peak_w: float | None
    gpu_joules: float | None
    gpu_j_per_tok: float | None
    cpu_mean_w: float | None
    cpu_joules: float | None
    total_mean_w: float | None
    total_joules: float | None
    total_j_per_tok: float | None
    load_s: float
    moe_note: str


def find_power_sensors() -> PowerSensors:
    """Locate readable GPU power hwmon / nvidia-smi and optional RAPL energy counters."""
    gpu_path: Path | None = None
    hwmon_root = Path("/sys/class/hwmon")
    if hwmon_root.is_dir():
        for entry in sorted(hwmon_root.iterdir()):
            name_f = entry / "name"
            pwr_f = entry / "power1_average"
            try:
                if name_f.is_file() and pwr_f.is_file() and os.access(pwr_f, os.R_OK):
                    label = name_f.read_text(encoding="utf-8", errors="ignore").strip().lower()
                    if "amdgpu" in label or "radeon" in label:
                        gpu_path = pwr_f
                        break
            except OSError:
                continue

    rapl_path: Path | None = None
    cand_rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    if cand_rapl.is_file() and os.access(cand_rapl, os.R_OK):
        rapl_path = cand_rapl

    return PowerSensors(
        gpu_power_path=gpu_path,
        nvidia_smi=shutil.which("nvidia-smi") if gpu_path is None else None,
        rapl_energy_path=rapl_path,
    )


def _read_gpu_watts(sensors: PowerSensors) -> float | None:
    if sensors.gpu_power_path is not None:
        try:
            uw = int(sensors.gpu_power_path.read_text(encoding="utf-8").strip())
            return uw / 1_000_000.0
        except (OSError, ValueError):
            return None
    if sensors.nvidia_smi:
        try:
            res = subprocess.run(
                [sensors.nvidia_smi, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            first = (res.stdout or "").strip().splitlines()[0]
            return float(first)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
    return None


def _read_rapl_uj(sensors: PowerSensors) -> int | None:
    if sensors.rapl_energy_path is None:
        return None
    try:
        return int(sensors.rapl_energy_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


class PowerSampler:
    """Samples GPU board Watts (and optional CPU RAPL energy) on a daemon thread."""

    def __init__(self, sensors: PowerSensors | None = None, interval_s: float = 0.1) -> None:
        self.sensors = sensors if sensors is not None else find_power_sensors()
        self.interval_s = max(0.05, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_samples: list[float] = []
        self._t0: float = 0.0
        self._t1: float = 0.0
        self._e0: int | None = None
        self._e1: int | None = None

    def start(self) -> None:
        self._gpu_samples.clear()
        self._stop.clear()
        self._t0 = time.monotonic()
        self._e0 = _read_rapl_uj(self.sensors)
        first = _read_gpu_watts(self.sensors)
        if first is not None:
            self._gpu_samples.append(first)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            w = _read_gpu_watts(self.sensors)
            if w is not None:
                self._gpu_samples.append(w)

    def stop(self) -> PowerSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._t1 = time.monotonic()
        self._e1 = _read_rapl_uj(self.sensors)
        dt = max(1e-6, self._t1 - self._t0)

        gpu_mean: float | None = None
        gpu_peak: float | None = None
        gpu_j: float | None = None
        if self._gpu_samples:
            gpu_mean = sum(self._gpu_samples) / len(self._gpu_samples)
            gpu_peak = max(self._gpu_samples)
            gpu_j = gpu_mean * dt

        cpu_mean: float | None = None
        cpu_j: float | None = None
        if self._e0 is not None and self._e1 is not None and self._e1 >= self._e0:
            cpu_j = (self._e1 - self._e0) / 1_000_000.0
            cpu_mean = cpu_j / dt

        return PowerSummary(
            samples=len(self._gpu_samples),
            duration_s=dt,
            gpu_mean_w=gpu_mean,
            gpu_peak_w=gpu_peak,
            gpu_joules=gpu_j,
            cpu_mean_w=cpu_mean,
            cpu_joules=cpu_j,
        )


def parse_llama_log_timings(log_slice: str) -> dict[str, Any]:
    """Extract latest prompt/eval timing, draft acceptance, and gintools note from log text."""
    out: dict[str, Any] = {
        "prompt_tokens": 0,
        "prompt_tps": 0.0,
        "eval_tokens": 0,
        "eval_tps": 0.0,
        "draft_acceptance": None,
        "note": "",
    }
    p_matches = _PROMPT_EVAL_RE.findall(log_slice)
    if p_matches:
        _ms, tok_s, tps_s = p_matches[-1]
        out["prompt_tokens"] = int(tok_s)
        out["prompt_tps"] = float(tps_s)
    e_matches = _EVAL_RE.findall(log_slice)
    if e_matches:
        _ms, tok_s, tps_s = e_matches[-1]
        out["eval_tokens"] = int(tok_s)
        out["eval_tps"] = float(tps_s)
    d_matches = _DRAFT_RE.findall(log_slice)
    if d_matches:
        out["draft_acceptance"] = float(d_matches[-1][0])
    n_matches = _GINTOOLS_RE.findall(log_slice)
    if n_matches:
        out["note"] = n_matches[-1].strip()
    return out


def _read_tail_from(path: Path, offset: int) -> tuple[str, int]:
    if not path.is_file():
        return "", 0
    size = path.stat().st_size
    start = offset if 0 <= offset <= size else 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(start)
        return f.read(), f.tell()


def _dry_run_chat(_msgs: list[dict[str, Any]], _decision: Any) -> tuple[str, str]:
    time.sleep(0.06)
    return "dry-run reply", ""


_TIER_FOR_CMD: dict[str, str] = {
    "/q3": "xs",
    "/caveman": "caveman",
    "/q4": "xl",
    "/auto": "xs",
}


def run_power_benchmark(
    *,
    modes: list[str],
    workloads: list[str],
    tier_cmd: str = "/caveman",
    spec_mode: str = "ngram",
    interval_s: float = 0.1,
    dry_run: bool = False,
    sensors: PowerSensors | None = None,
    on_record: Callable[[BenchRecord], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[BenchRecord]:
    """Run fair cold-history prompts via ReplSession across prefer modes and sample wattage/timings."""
    eff_sensors = sensors if sensors is not None else find_power_sensors()
    results: list[BenchRecord] = []

    with tempfile.TemporaryDirectory(prefix="gin_watt_bench_") as tmp:
        tmp_dir = Path(tmp)
        log_path = DEFAULT_LOG_PATH
        session_kwargs: dict[str, Any] = {
            "state": AgentState(autonomy="cautious", cwd=tmp),
            "plan_path": tmp_dir / "plan.json",
            "state_path": tmp_dir / "state.md",
            "allow_path": tmp_dir / "allow.txt",
            "overnight_summary_path": tmp_dir / "summary.md",
            "out": io.StringIO(),
        }
        if dry_run:
            session_kwargs["chat_fn"] = _dry_run_chat

        session = ReplSession(**session_kwargs)
        try:
            if tier_cmd in _TIER_FOR_CMD:
                session.handle_line(tier_cmd)
            session.handle_line(f"/spec {spec_mode}")
            target_tier = _TIER_FOR_CMD.get(tier_cmd, "xs")

            for mode in modes:
                session.handle_line(f"/prefer {mode}")
                load_s = 0.0
                if not dry_run:
                    if on_status is not None:
                        on_status(f"[loading] mode={mode} tier={target_tier} spec={spec_mode}...")
                    t_load = time.monotonic()
                    session.server_manager.ensure_tier(session.state, target_tier)
                    load_s = time.monotonic() - t_load

                for idx, wl in enumerate(workloads):
                    # Reset chat history before each workload so prompt sizes & n-gram history stay fair across modes.
                    session.state.msgs.clear()
                    prompt = DEFAULT_PROMPTS.get(wl, wl)
                    offset = log_path.stat().st_size if log_path.is_file() else 0

                    sampler = PowerSampler(sensors=eff_sensors, interval_s=interval_s)
                    sampler.start()
                    t_start = time.monotonic()
                    session.handle_line(prompt)
                    wall_s = max(1e-6, time.monotonic() - t_start)
                    pwr = sampler.stop()

                    log_slice, _ = _read_tail_from(log_path, offset)
                    parsed = parse_llama_log_timings(log_slice)
                    eval_tps = parsed["eval_tps"] or float(getattr(session, "_stream_tps", 0.0) or 0.0)
                    eval_tok = parsed["eval_tokens"]
                    vram = detect_vram()
                    vram_gib = round(vram.used_bytes / (1024 ** 3), 2) if vram else None
                    gtt_gib = (
                        round((vram.gtt_total_bytes - vram.gtt_free_bytes) / (1024 ** 3), 2)
                        if vram and vram.gtt_total_bytes > 0
                        else None
                    )
                    j_per_tok = (
                        round(pwr.gpu_joules / eval_tok, 2)
                        if (pwr.gpu_joules is not None and eval_tok > 0)
                        else None
                    )
                    tot_w: float | None = None
                    tot_j: float | None = None
                    tot_j_tok: float | None = None
                    if pwr.gpu_mean_w is not None and pwr.cpu_mean_w is not None:
                        tot_w = pwr.gpu_mean_w + pwr.cpu_mean_w
                        tot_j = (pwr.gpu_joules or 0.0) + (pwr.cpu_joules or 0.0)
                        if eval_tok > 0:
                            tot_j_tok = tot_j / eval_tok
                    note = parsed["note"] or getattr(session.server_manager, "last_moe_note", "") or mode

                    rec = BenchRecord(
                        mode=mode,
                        workload=wl,
                        tier=tier_cmd.lstrip("/") or "auto",
                        spec=spec_mode,
                        wall_s=round(wall_s, 2),
                        prompt_tokens=parsed["prompt_tokens"],
                        prompt_tps=round(parsed["prompt_tps"], 1),
                        eval_tokens=eval_tok,
                        eval_tps=round(eval_tps, 2),
                        draft_acceptance=parsed["draft_acceptance"],
                        vram_used_gib=vram_gib,
                        gtt_used_gib=gtt_gib,
                        gpu_mean_w=round(pwr.gpu_mean_w, 1) if pwr.gpu_mean_w is not None else None,
                        gpu_peak_w=round(pwr.gpu_peak_w, 1) if pwr.gpu_peak_w is not None else None,
                        gpu_joules=round(pwr.gpu_joules, 1) if pwr.gpu_joules is not None else None,
                        gpu_j_per_tok=j_per_tok,
                        cpu_mean_w=round(pwr.cpu_mean_w, 1) if pwr.cpu_mean_w is not None else None,
                        cpu_joules=round(pwr.cpu_joules, 1) if pwr.cpu_joules is not None else None,
                        total_mean_w=round(tot_w, 1) if tot_w is not None else None,
                        total_joules=round(tot_j, 1) if tot_j is not None else None,
                        total_j_per_tok=round(tot_j_tok, 2) if tot_j_tok is not None else None,
                        load_s=round(load_s, 2) if idx == 0 else 0.0,
                        moe_note=note,
                    )
                    results.append(rec)
                    if on_record is not None:
                        on_record(rec)
        finally:
            session.shutdown()
    return results


def format_row(r: BenchRecord) -> str:
    draft_s = f"{r.draft_acceptance * 100:5.1f}%" if r.draft_acceptance is not None else "   n/a"
    vram_s = f"{r.vram_used_gib:5.2f}G" if r.vram_used_gib is not None else "   n/a"
    gw_s = f"{r.gpu_mean_w:5.1f}W" if r.gpu_mean_w is not None else "   n/a"
    cw_s = f"{r.cpu_mean_w:5.1f}W" if r.cpu_mean_w is not None else "   n/a"
    tw_s = f"{r.total_mean_w:5.1f}W" if r.total_mean_w is not None else "   n/a"
    tj_s = f"{r.total_joules:6.0f}J" if r.total_joules is not None else "    n/a"
    jt_s = f"{r.total_j_per_tok:5.1f}" if r.total_j_per_tok is not None else "  n/a"
    return (
        f"{r.mode:9s} {r.workload:6s} {r.load_s:5.1f} {r.wall_s:6.1f} {r.prompt_tokens:6d} {r.prompt_tps:7.1f} "
        f"{r.eval_tokens:5d} {r.eval_tps:6.1f} {draft_s:>6s} {vram_s:>6s} {gw_s:>6s} {cw_s:>6s} {tw_s:>6s} {tj_s:>7s} {jt_s:>5s}"
    )


def format_header() -> str:
    hdr = (
        f"{'mode':9s} {'work':6s} {'load':>5s} {'wall_s':>6s} {'p_tok':>6s} {'p_tps':>7s} "
        f"{'e_tok':>5s} {'e_tps':>6s} {'draft':>6s} {'VRAM':>6s} {'GPU_W':>6s} {'CPU_W':>6s} {'Tot_W':>6s} {'Tot_J':>7s} {'J/tok':>5s}"
    )
    return hdr + "\n" + "-" * len(hdr)


def format_report(records: list[BenchRecord]) -> str:
    """Format benchmark results into a readable fixed-width summary table."""
    lines = [format_header()]
    lines.extend(format_row(r) for r in records)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Benchmark prometheus wattage and t/s across /prefer modes")
    parser.add_argument("--modes", default="cpu-only,cpu,balanced,gpu", help="Comma-separated /prefer modes")
    parser.add_argument("--workloads", default="prose,repeat", help="Comma-separated workloads: prose,repeat")
    parser.add_argument("--tier", choices=("auto", "q3", "q4", "caveman"), default="caveman", help="Tier command")
    parser.add_argument("--spec", default="ngram", help="/spec mode (default|ngram|ngram-strict|off)")
    parser.add_argument("--interval", type=float, default=0.1, help="Sensor sampling interval seconds")
    parser.add_argument("--dry-run", action="store_true", help="Mock chat inference for offline test verification")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON benchmark records")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    sensors = find_power_sensors()
    print(
        f"[sensors] gpu={sensors.gpu_power_path or sensors.nvidia_smi or 'none'} "
        f"| cpu_rapl={sensors.rapl_energy_path or 'root-only/unavailable'}",
        flush=True,
    )
    print("\n" + format_header(), flush=True)
    records = run_power_benchmark(
        modes=modes,
        workloads=workloads,
        tier_cmd=f"/{args.tier}",
        spec_mode=args.spec,
        interval_s=args.interval,
        dry_run=args.dry_run,
        sensors=sensors,
        on_record=lambda rec: print(format_row(rec), flush=True),
        on_status=lambda msg: print(msg, flush=True),
    )
    if args.json_out:
        out_p = Path(args.json_out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")
        print(f"\n[saved] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
