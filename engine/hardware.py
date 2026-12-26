"""VRAM probing, GGUF shard/layer sizing, and dynamic --n-cpu-moe offload calculation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

_SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)

# GGUF v2/v3 metadata scalar sizes (type_id -> byte length, excluding strings/arrays)
_GGUF_FIXED_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass(frozen=True, slots=True)
class VramInfo:
    """Snapshot of compute GPU VRAM and system/GTT addressable headroom."""

    total_bytes: int
    used_bytes: int
    free_bytes: int
    gtt_total_bytes: int = 0
    gtt_free_bytes: int = 0
    source: str = "unknown"


@dataclass(frozen=True, slots=True)
class DynamicResourcePlan:
    """Runtime CPU, RAM, VRAM, and parallel slot allocation computed from live telemetry."""

    parallel_slots: int
    swarm_workers: int
    cpu_threads: int
    n_cpu_moe: int | None
    free_ram_gib: float
    free_vram_gib: float
    load_1m: float
    pressure: str  # "low" | "moderate" | "high"
    note: str


@dataclass(frozen=True, slots=True)
class AutoModelProfile:
    """Downloadable GGUF + runtime target matched to local hardware and workload need."""

    tier_class: str
    need: str
    repo_id: str
    preferred_quants: tuple[str, ...]
    ctx_size: int
    prefer_device: str
    approx_gib: float
    remote_lane: str
    reason: str


@dataclass(frozen=True, slots=True)
class LocalGgufInfo:
    """Discovered local GGUF model with full shard size and alias metadata."""

    path: Path
    total_bytes: int
    shards: int
    alias: str
    source_kind: str  # "hf-cache" | "models" | "downloads" | "custom"
    is_diffusion: bool = False
    is_mmproj: bool = False

    @property
    def total_gib(self) -> float:
        return self.total_bytes / (1024.0 ** 3)


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8", errors="replace").strip())
    except (OSError, ValueError):
        return None


def detect_vram() -> VramInfo | None:
    """Probe free VRAM across Linux DRM sysfs, amd-smi, or nvidia-smi."""
    best: VramInfo | None = None
    drm_root = Path("/sys/class/drm")
    if drm_root.is_dir():
        for card in sorted(drm_root.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev = card / "device"
            tot = _read_int_file(dev / "mem_info_vram_total")
            used = _read_int_file(dev / "mem_info_vram_used")
            if tot is None or tot <= 0 or used is None:
                continue
            gtt_tot = _read_int_file(dev / "mem_info_gtt_total") or 0
            gtt_used = _read_int_file(dev / "mem_info_gtt_used") or 0
            cand = VramInfo(
                total_bytes=tot,
                used_bytes=max(0, used),
                free_bytes=max(0, tot - used),
                gtt_total_bytes=max(0, gtt_tot),
                gtt_free_bytes=max(0, gtt_tot - gtt_used),
                source=f"drm:{card.name}",
            )
            if best is None or cand.total_bytes > best.total_bytes:
                best = cand
    if best is not None:
        return best

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.splitlines()[0].split(",")]
                if len(parts) == 3:
                    mib = 1024 * 1024
                    return VramInfo(
                        total_bytes=int(float(parts[0]) * mib),
                        used_bytes=int(float(parts[1]) * mib),
                        free_bytes=int(float(parts[2]) * mib),
                        source="nvidia-smi",
                    )
        except Exception:
            pass

    if shutil.which("amd-smi"):
        try:
            proc = subprocess.run(["amd-smi", "metric", "-m", "--json"], capture_output=True, text=True, timeout=2.0)
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    mem = data[0].get("mem_usage") or {}
                    tot_mb = int(mem.get("total_vram", {}).get("value") or 0)
                    used_mb = int(mem.get("used_vram", {}).get("value") or 0)
                    if tot_mb > 0:
                        mib = 1024 * 1024
                        return VramInfo(
                            total_bytes=tot_mb * mib,
                            used_bytes=max(0, used_mb * mib),
                            free_bytes=max(0, (tot_mb - used_mb) * mib),
                            source="amd-smi",
                        )
        except Exception:
            pass
    return None


def _resolve_gguf_shards(model_path: Path) -> list[Path]:
    """Return all GGUF shard paths matching a split file, or [model_path] if single."""
    m = _SPLIT_GGUF_RE.match(model_path.name)
    if m and model_path.parent.is_dir():
        prefix, _idx_str, count_str, ext = m.groups()
        count = int(count_str)
        expected = [model_path.parent / f"{prefix}-{i:05d}-of-{count:05d}{ext}" for i in range(1, count + 1)]
        existing = [p for p in expected if p.exists()]
        if existing:
            return existing
    return [model_path] if model_path.exists() else []


def _read_gguf_str(f: Any) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    if n > 1_048_576:
        raise ValueError("gguf string too large")
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_val(f: Any, vtype: int) -> None:
    if vtype == 8:  # STRING
        _read_gguf_str(f)
        return
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if count > 5_000_000:
            raise ValueError("gguf array too large")
        fixed = _GGUF_FIXED_SIZES.get(elem_type)
        if fixed is not None:
            f.seek(fixed * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(f, elem_type)
        return
    fixed = _GGUF_FIXED_SIZES.get(vtype)
    if fixed is None:
        raise ValueError(f"unknown gguf type {vtype}")
    f.seek(fixed, os.SEEK_CUR)


def _read_gguf_block_count(model_path: Path, default_layers: int = 40) -> int:
    """Parse *.block_count from a GGUF v2/v3 header using stdlib struct."""
    if not model_path.is_file():
        return default_layers
    try:
        with open(model_path, "rb") as f:
            if f.read(4) != b"GGUF":
                return default_layers
            (version,) = struct.unpack("<I", f.read(4))
            if version < 2:
                return default_layers
            _tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            for _ in range(min(kv_count, 4096)):
                key = _read_gguf_str(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key.endswith(".block_count") and vtype in (2, 3, 4, 5, 10, 11):
                    fmt = {2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
                    (val,) = struct.unpack(fmt, f.read(_GGUF_FIXED_SIZES[vtype]))
                    if 1 <= int(val) <= 256:
                        return int(val)
                    continue
                _skip_gguf_val(f, vtype)
    except (OSError, ValueError, struct.error):
        pass
    return default_layers


def read_gguf_layout(model_path: str | Path) -> tuple[int, int]:
    """Return (total_model_bytes_across_shards, n_layers) for model_path."""
    path = Path(os.path.expanduser(str(model_path)))
    shards = _resolve_gguf_shards(path)
    total_bytes = 0
    for s in shards:
        try:
            total_bytes += s.resolve().stat().st_size
        except OSError:
            pass
    first = shards[0] if shards else path
    return total_bytes, _read_gguf_block_count(first)


def _inspect_gguf_tensor_bytes(model_path: str | Path) -> tuple[int, int] | None:
    """Return (gpu_weight_bytes, moe_expert_bytes) from GGUF tensor offsets, or None."""
    path = Path(os.path.expanduser(str(model_path)))
    shards = _resolve_gguf_shards(path)
    if not shards or not all(s.is_file() for s in shards):
        return None
    gpu_total = 0
    moe_total = 0
    try:
        for shard in shards:
            fsize = shard.resolve().stat().st_size
            with shard.open("rb") as f:
                if f.read(4) != b"GGUF":
                    return None
                ver, tc, kvc = struct.unpack("<IQQ", f.read(20))
                if ver not in (2, 3) or tc > 500_000 or kvc > 50_000:
                    return None
                align = 32
                for _ in range(kvc):
                    key = _read_gguf_str(f)
                    (vtype,) = struct.unpack("<I", f.read(4))
                    if key == "general.alignment" and vtype == 4:
                        (align,) = struct.unpack("<I", f.read(4))
                        align = max(1, align)
                    else:
                        _skip_gguf_val(f, vtype)
                items: list[tuple[int, str]] = []
                for _ in range(tc):
                    tname = _read_gguf_str(f)
                    (nd,) = struct.unpack("<I", f.read(4))
                    f.read(nd * 8 + 4)
                    (off,) = struct.unpack("<Q", f.read(8))
                    items.append((off, tname))
                data_start = ((f.tell() + align - 1) // align) * align
            items.sort()
            data_len = max(0, fsize - data_start)
            for idx, (off, tname) in enumerate(items):
                nxt = items[idx + 1][0] if idx + 1 < len(items) else data_len
                sz = max(0, nxt - off)
                # per_layer_token_embd stays in CPU_Mapped host RAM; .nextn. (~8 MiB) is skipped when MTP is off.
                if tname == "per_layer_token_embd.weight" or ".nextn." in tname:
                    continue
                gpu_total += sz
                if ("_exps." in tname or "_chexps." in tname) and tname.startswith("blk."):
                    moe_total += sz
    except (OSError, ValueError, struct.error):
        return None
    if gpu_total <= 0:
        return None
    return gpu_total, (moe_total if moe_total > 0 else int(gpu_total * 0.88))


def _flag_value(argv: Sequence[str], names: tuple[str, ...]) -> str:
    for i, tok in enumerate(argv):
        if tok in names and i + 1 < len(argv):
            return str(argv[i + 1]).strip()
    return ""


def estimate_kv_cache_bytes(argv: Sequence[str], *, n_layers: int = 40) -> int:
    """Estimate KV cache + runtime scratch buffer footprint from llama-server flags."""
    ctx_raw = _flag_value(argv, ("-c", "--ctx-size"))
    try:
        ctx = max(512, int(ctx_raw)) if ctx_raw else 32768
    except ValueError:
        ctx = 32768

    np_raw = _flag_value(argv, ("-np", "--parallel"))
    try:
        slots = max(1, int(np_raw)) if np_raw else 1
    except ValueError:
        slots = 1

    ctk = _flag_value(argv, ("-ctk", "--cache-type-k")).lower()
    kv_bytes_per_elem = 1.0 if "q8" in ctk else (0.5 if "q4" in ctk else 2.0)
    # Conservative runtime estimate (~56 KB/tok for 40L at f16, scaled by cache quant + 512MiB compute scratch)
    per_tok = 1400.0 * max(1, n_layers) * (kv_bytes_per_elem / 2.0)
    return int(ctx * slots * per_tok + 512 * 1024 * 1024)


_PREFER_PROFILES: dict[str, tuple[float, float]] = {
    # mode: (reserve_gib, min_free_share_of_vram)
    "gpu": (0.25, 0.0),
    "balanced": (1.5, 0.0),
    "cpu": (4.5, 0.55),
}


def compute_n_cpu_moe(
    model_path: str | Path,
    argv: Sequence[str],
    *,
    prefer: str = "balanced",
    vram_info: VramInfo | None = None,
) -> tuple[int | None, str]:
    """Compute safe --n-cpu-moe from dedicated VRAM + GGUF tensor layout, or None if unavailable."""
    mode = (prefer or "balanced").strip().lower()
    if mode in ("auto", "default"):
        mode = "balanced"
    if mode not in _PREFER_PROFILES:
        mode = "balanced"

    info = vram_info if vram_info is not None else detect_vram()
    total_bytes, n_layers = read_gguf_layout(model_path)
    if info is None or total_bytes <= 0 or n_layers <= 0:
        return None, "hardware/model layout unavailable"

    tensor_layout = _inspect_gguf_tensor_bytes(model_path)
    if tensor_layout is not None:
        gpu_model_bytes, moe_bytes = tensor_layout
    else:
        gpu_model_bytes = total_bytes
        moe_bytes = int(total_bytes * 0.88)

    kv_bytes = estimate_kv_cache_bytes(argv, n_layers=n_layers)
    gib = 1024 ** 3
    reserve_gib, min_free_share = _PREFER_PROFILES[mode]
    reserve_bytes = max(int(reserve_gib * gib), int(info.free_bytes * min_free_share))

    # Only treat GTT as VRAM on integrated APUs with small carved-out VRAM (< 4 GiB) and large GTT.
    unified_gtt = info.gtt_free_bytes if (info.total_bytes < 4 * gib and info.gtt_total_bytes >= 8 * gib) else 0
    addressable_bytes = info.free_bytes + int(max(0, unified_gtt) * 0.85)
    budget = max(0, addressable_bytes - kv_bytes - reserve_bytes)

    if gpu_model_bytes <= budget:
        n_cpu = max(4, n_layers // 4) if mode == "cpu" else 0
        return (
            n_cpu,
            f"{mode}: n_cpu_moe={n_cpu}/{n_layers} ({info.free_bytes / gib:.1f}G VRAM free, {gpu_model_bytes / gib:.1f}G GPU weights)",
        )

    non_moe = max(0.0, gpu_model_bytes - moe_bytes)
    gpu_for_moe = max(0.0, budget - non_moe)
    fit_layers = int(math.floor((gpu_for_moe / max(1.0, moe_bytes)) * n_layers))
    n_cpu = max(0, min(n_layers, n_layers - fit_layers))
    return (
        n_cpu,
        f"{mode}: n_cpu_moe={n_cpu}/{n_layers} ({info.free_bytes / gib:.1f}G VRAM free, {gpu_model_bytes / gib:.1f}G GPU weights)",
    )


def _strip_flags(
    argv: Sequence[str],
    value_flags: tuple[str, ...],
    prefix_flags: tuple[str, ...],
) -> list[str]:
    """Return argv without the specified option flags and their attached values."""
    out: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok in value_flags:
            skip_next = True
            continue
        if tok.startswith(prefix_flags):
            continue
        out.append(tok)
    return out


def detect_physical_cores() -> int:
    """Return physical CPU core count (excluding SMT siblings) with a safe fallback."""
    try:
        pairs: set[tuple[str, str]] = set()
        for cpu_dir in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
            core_f = cpu_dir / "topology" / "core_id"
            pkg_f = cpu_dir / "topology" / "physical_package_id"
            if core_f.is_file():
                pkg = pkg_f.read_text(encoding="utf-8").strip() if pkg_f.is_file() else "0"
                pairs.add((pkg, core_f.read_text(encoding="utf-8").strip()))
        if pairs:
            return len(pairs)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


def apply_moe_offload_flag(argv: Sequence[str], n_cpu_moe: int | None) -> list[str]:
    """Return a copy of argv with --n-cpu-moe set to N (or removed when N == 0)."""
    if n_cpu_moe is None:
        return list(argv)
    out = _strip_flags(argv, ("--n-cpu-moe", "-ncmoe"), ("--n-cpu-moe=",))
    if n_cpu_moe > 0:
        out.extend(["--n-cpu-moe", str(int(n_cpu_moe))])
    return out


def apply_cpu_only_flags(argv: Sequence[str], *, cpu_threads: int | None = None) -> list[str]:
    """Force 100% CPU execution (-dev none -ngl 0) and strip GPU offload flags."""
    out = _strip_flags(
        argv,
        ("--n-cpu-moe", "-ncmoe", "-ngl", "--gpu-layers", "--n-gpu-layers", "-dev", "--device"),
        ("--n-cpu-moe=", "-ngl=", "--gpu-layers=", "--n-gpu-layers=", "-dev=", "--device="),
    )
    out.extend(["-dev", "none", "-ngl", "0"])
    has_threads = any(
        tok in ("-t", "--threads") or tok.startswith(("-t=", "--threads="))
        for tok in out
    )
    if not has_threads:
        threads = int(cpu_threads) if cpu_threads and int(cpu_threads) > 0 else detect_physical_cores()
        out.extend(["-t", str(threads)])
    return out


VALID_SPEC_MODES = ("default", "off", "ngram", "ngram-strict", "ngram-cache", "ngram-simple")

_SPEC_FLAG_MAP: dict[str, tuple[str, ...]] = {
    "ngram": (
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "16",
        "--spec-ngram-mod-n-min", "32",
        "--spec-ngram-mod-n-max", "64",
    ),
    "ngram-strict": ("--spec-type", "ngram-mod"),
    "ngram-cache": ("--spec-type", "ngram-cache"),
    "ngram-simple": ("--spec-type", "ngram-simple"),
}

_SPEC_STRIP_VALUE_FLAGS = (
    "--spec-type",
    "--spec-ngram-mod-n-match",
    "--spec-ngram-mod-n-min",
    "--spec-ngram-mod-n-max",
    "--spec-ngram-simple-size-n",
    "--spec-ngram-simple-size-m",
    "--spec-ngram-simple-min-hits",
)
_SPEC_STRIP_PREFIX_FLAGS = tuple(f"{f}=" for f in _SPEC_STRIP_VALUE_FLAGS)


def normalize_spec_mode(value: str | None) -> str:
    norm = (value or "default").strip().lower().replace("_", "-")
    if norm in ("on", "ngram-mod", "mod", "1", "true", "yes"):
        return "ngram"
    if norm in ("none", "disabled", "0", "false"):
        return "off"
    return norm if norm in VALID_SPEC_MODES else "default"


def apply_spec_mode_flags(argv: Sequence[str], spec_mode: str = "default") -> list[str]:
    """Return a copy of argv with llama-server speculative n-gram flags updated."""
    mode = normalize_spec_mode(spec_mode)
    if mode == "default":
        return list(argv)
    out = _strip_flags(argv, _SPEC_STRIP_VALUE_FLAGS, _SPEC_STRIP_PREFIX_FLAGS)
    extra = _SPEC_FLAG_MAP.get(mode)
    if extra:
        out.extend(extra)
    return out


def detect_available_ram_bytes() -> int:
    """Return available system RAM in bytes from /proc/meminfo, or 0 if unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return max(0, kb * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 0


def recommend_parallel_slots(max_slots: int = 4) -> int:
    """Estimate safe llama-server `--parallel N` count from available RAM, VRAM, and CPU cores."""
    cap = max(1, int(max_slots))
    ram_gib = detect_available_ram_bytes() / (1024.0 ** 3)
    cores = detect_physical_cores()
    vram = detect_vram()
    vram_gib = (vram.total_bytes / (1024.0 ** 3)) if vram is not None else 0.0
    if ram_gib >= 28.0 and cores >= 6:
        return min(cap, 4)
    if ram_gib >= 14.0 or vram_gib >= 14.0:
        return min(cap, 2)
    return 1


def apply_parallel_flags(argv: Sequence[str], parallel_slots: int = 1) -> list[str]:
    """Ensure `-np <N>` + `--cont-batching` are applied when parallel_slots > 1."""
    slots = max(1, int(parallel_slots))
    if slots <= 1:
        return list(argv)
    out = _strip_flags(argv, ("-np", "--parallel"), ("-np=", "--parallel="))
    out.extend(["--parallel", str(slots)])
    if "-cb" not in out and "--cont-batching" not in out:
        out.append("--cont-batching")
    return out


def detect_cpu_load_1m() -> float:
    """Return 1-minute system load average cleanly across POSIX platforms."""
    try:
        return max(0.0, float(os.getloadavg()[0]))
    except (OSError, AttributeError):
        return 0.0


def apply_cpu_threads_flag(argv: Sequence[str], cpu_threads: int | None) -> list[str]:
    """Set `-t <N>` thread count when cpu_threads > 0 cleanly."""
    if cpu_threads is None or int(cpu_threads) <= 0:
        return list(argv)
    out = _strip_flags(argv, ("-t", "--threads"), ("-t=", "--threads="))
    out.extend(["-t", str(int(cpu_threads))])
    return out


def allocate_dynamic_resources(
    *,
    desired_workers: int = 1,
    model_path: str | Path = "",
    argv: Sequence[str] = (),
    prefer: str = "default",
    max_slots: int = 4,
    vram_info: VramInfo | None = None,
    ram_bytes: int | None = None,
    load_1m: float | None = None,
    physical_cores: int | None = None,
) -> DynamicResourcePlan:
    """Compute live parallel slots, worker concurrency, CPU threads, and MoE offload headroom."""
    cores = max(1, int(physical_cores) if physical_cores is not None else detect_physical_cores())
    free_ram_b = max(0, int(ram_bytes) if ram_bytes is not None else detect_available_ram_bytes())
    free_ram_gib = free_ram_b / (1024.0 ** 3)
    load = max(0.0, float(load_1m) if load_1m is not None else detect_cpu_load_1m())
    info = vram_info if vram_info is not None else detect_vram()
    free_vram_gib = (info.free_bytes / (1024.0 ** 3)) if info is not None else 0.0

    want_w = max(1, min(max(1, int(max_slots)), int(desired_workers)))
    if free_ram_gib > 0.0 and free_ram_gib < 8.0:
        pressure = "high"
    elif info is not None and free_vram_gib < 2.2:
        pressure = "high"
    elif load >= cores * 1.15:
        pressure = "high"
    elif (free_ram_gib > 0.0 and free_ram_gib < 18.0) or load >= cores * 0.75:
        pressure = "moderate"
    else:
        pressure = "low"

    if pressure == "high":
        eff_workers = 1
        eff_slots = 1
    elif pressure == "moderate":
        eff_workers = min(want_w, 2)
        eff_slots = max(1, min(eff_workers, 2))
    else:
        if free_ram_gib >= 28.0 and cores >= 6:
            hw_cap = min(max(1, int(max_slots)), 4)
        elif free_ram_gib >= 14.0 or free_vram_gib >= 14.0:
            hw_cap = min(max(1, int(max_slots)), 2)
        else:
            hw_cap = 1
        eff_workers = min(want_w, hw_cap)
        eff_slots = eff_workers

    # Reserve threads proportionally under load so background workers stay responsive without thrashing.
    headroom_threads = max(2, cores - int(round(min(cores * 0.5, load * 0.5))))
    if cores == 1:
        headroom_threads = 1

    eff_prefer = (prefer or "default").strip().lower()
    n_cpu: int | None = None
    moe_note = ""
    if eff_prefer == "cpu-only":
        n_cpu = None
    elif model_path and (eff_prefer != "default" or eff_slots > 1 or pressure == "high"):
        calc_prefer = "cpu" if (eff_prefer == "default" and pressure == "high") else eff_prefer
        sized_argv = apply_parallel_flags(argv, eff_slots)
        n_cpu, moe_note = compute_n_cpu_moe(
            model_path,
            sized_argv,
            prefer=calc_prefer,
            vram_info=info,
        )

    parts = [
        f"pressure={pressure}",
        f"workers={eff_workers}",
        f"slots={eff_slots}",
        f"threads={headroom_threads}/{cores}",
        f"ram={free_ram_gib:.1f}G",
    ]
    if info is not None:
        parts.append(f"vram={free_vram_gib:.1f}G")
    if n_cpu is not None:
        parts.append(f"n_cpu_moe={n_cpu}")
    elif moe_note:
        parts.append(moe_note)

    return DynamicResourcePlan(
        parallel_slots=eff_slots,
        swarm_workers=eff_workers,
        cpu_threads=headroom_threads,
        n_cpu_moe=n_cpu,
        free_ram_gib=round(free_ram_gib, 2),
        free_vram_gib=round(free_vram_gib, 2),
        load_1m=round(load, 2),
        pressure=pressure,
        note=" | ".join(parts),
    )


_UNSET_VRAM: VramInfo | None = object()  # type: ignore[assignment]


def select_auto_model_profile(
    need: str = "coding",
    *,
    vram_info: VramInfo | None = _UNSET_VRAM,
    ram_bytes: int | None = None,
    physical_cores: int | None = None,
) -> AutoModelProfile:
    """Choose local GGUF profile while preserving remote_lane='tee' intent."""
    from dataclasses import replace
    prof = _select_auto_model_profile_impl(
        need,
        vram_info=vram_info,
        ram_bytes=ram_bytes,
        physical_cores=physical_cores,
    )
    raw_need = (need or "coding").strip().lower()
    if raw_need in ("tee", "private"):
        return replace(prof, remote_lane="tee")
    return prof


def _select_auto_model_profile_impl(
    need: str = "coding",
    *,
    vram_info: VramInfo | None = _UNSET_VRAM,
    ram_bytes: int | None = None,
    physical_cores: int | None = None,
) -> AutoModelProfile:
    """Choose the best local GGUF repo, quant, context size, and offload mode for live hardware + need."""
    info = detect_vram() if vram_info is _UNSET_VRAM else vram_info
    tot_vram = (info.total_bytes / (1024.0 ** 3)) if info is not None else 0.0
    ram_gib = (ram_bytes if ram_bytes is not None else detect_available_ram_bytes()) / (1024.0 ** 3)
    cores = max(1, int(physical_cores) if physical_cores is not None else detect_physical_cores())
    eff_need = (need or "coding").strip().lower()
    if eff_need in ("abliterated", "heretic", "unfiltered"):
        eff_need = "uncensored"
    elif eff_need in ("tee", "private"):
        eff_need = "coding"

    if tot_vram >= 20.0:
        if eff_need == "uncensored" and ram_gib >= 48.0:
            return AutoModelProfile(
                tier_class="high_vram",
                need=eff_need,
                repo_id="nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF",
                preferred_quants=("MXFP4_MOE", "IQ4_XS", "Q4_K_M"),
                ctx_size=32768,
                prefer_device="balanced",
                approx_gib=51.0,
                remote_lane="uncensored",
                reason=(
                    f"{tot_vram:.1f} GiB VRAM + {ram_gib:.1f} GiB RAM fits "
                    "Mistral-5-Nano-95B-A7B MXFP4 MoE via --moe-cache-fit (~7B active/token)"
                ),
            )
        if eff_need == "uncensored":
            return AutoModelProfile(
                tier_class="high_vram",
                need=eff_need,
                repo_id="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
                preferred_quants=("IQ4_XS", "Q4_K_M", "Q4_K_S"),
                ctx_size=32768,
                prefer_device="gpu",
                approx_gib=29.8,
                remote_lane="uncensored",
                reason=f"{tot_vram:.1f} GiB VRAM fits 35B-A3B MoE uncensored smoothly",
            )
        return AutoModelProfile(
            tier_class="high_vram",
            need=eff_need,
            repo_id="Qwen/Qwen2.5-Coder-32B-Instruct-GGUF",
            preferred_quants=("Q4_K_M", "Q4_K_S", "IQ4_XS"),
            ctx_size=32768,
            prefer_device="gpu",
            approx_gib=19.5,
            remote_lane="coding",
            reason=f"{tot_vram:.1f} GiB VRAM fits 32B Coder cleanly",
        )

    if tot_vram >= 11.0:
        if eff_need == "uncensored" and ram_gib >= 48.0:
            return AutoModelProfile(
                tier_class="mid_vram",
                need=eff_need,
                repo_id="nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF",
                preferred_quants=("MXFP4_MOE", "IQ4_XS", "Q4_K_M"),
                ctx_size=32768,
                prefer_device="balanced",
                approx_gib=51.0,
                remote_lane="uncensored",
                reason=(
                    f"{tot_vram:.1f} GiB VRAM + {ram_gib:.1f} GiB RAM fits "
                    "Mistral-5-Nano-95B-A7B MXFP4 MoE via --moe-cache-fit (~7B active/token)"
                ),
            )
        if eff_need == "uncensored":
            if ram_gib >= 30.0:
                return AutoModelProfile(
                    tier_class="mid_vram",
                    need=eff_need,
                    repo_id="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
                    preferred_quants=("IQ4_XS", "Q4_K_M", "Q4_K_S"),
                    ctx_size=32768,
                    prefer_device="balanced",
                    approx_gib=29.8,
                    remote_lane="uncensored",
                    reason=(
                        f"{tot_vram:.1f} GiB VRAM + {ram_gib:.1f} GiB RAM fits "
                        "35B-A3B MoE uncensored via hybrid --n-cpu-moe offload (~3B active/token)"
                    ),
                )
            return AutoModelProfile(
                tier_class="mid_vram",
                need=eff_need,
                repo_id="bartowski/mlabonne_Qwen3-8B-abliterated-GGUF",
                preferred_quants=("Q4_K_M", "Q5_K_M", "Q4_K_S"),
                ctx_size=32768,
                prefer_device="gpu",
                approx_gib=5.0,
                remote_lane="uncensored",
                reason=f"{tot_vram:.1f} GiB VRAM runs Qwen3-8B abliterated 100% on GPU at max speed",
            )
        if ram_gib >= 24.0:
            return AutoModelProfile(
                tier_class="mid_vram",
                need=eff_need,
                repo_id="unsloth/Qwen3-30B-A3B-GGUF",
                preferred_quants=("IQ4_XS", "Q4_K_M", "Q4_K_S"),
                ctx_size=32768,
                prefer_device="balanced",
                approx_gib=16.5,
                remote_lane="coding",
                reason=(
                    f"{tot_vram:.1f} GiB VRAM + {ram_gib:.1f} GiB RAM fits "
                    "Qwen3-30B-A3B MoE via hybrid --n-cpu-moe offload (~3B active/token)"
                ),
            )
        return AutoModelProfile(
            tier_class="mid_vram",
            need=eff_need,
            repo_id="unsloth/Qwen3-14B-GGUF",
            preferred_quants=("Q4_K_M", "Q4_K_S", "IQ4_XS"),
            ctx_size=32768,
            prefer_device="gpu",
            approx_gib=9.0,
            remote_lane="coding",
            reason=f"{tot_vram:.1f} GiB VRAM runs Qwen3-14B Q4_K_M 100% on GPU + 32k ctx",
        )

    if tot_vram >= 6.0:
        if eff_need == "uncensored":
            return AutoModelProfile(
                tier_class="entry_vram",
                need=eff_need,
                repo_id="bartowski/mlabonne_Qwen3-8B-abliterated-GGUF",
                preferred_quants=("Q4_K_M", "Q4_K_S", "Q4_0"),
                ctx_size=24576,
                prefer_device="gpu",
                approx_gib=5.0,
                remote_lane="uncensored",
                reason=f"{tot_vram:.1f} GiB VRAM fits 8B abliterated Q4_K_M",
            )
        return AutoModelProfile(
            tier_class="entry_vram",
            need=eff_need,
            repo_id="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
            preferred_quants=("Q4_K_M", "Q4_K_S", "Q4_0"),
            ctx_size=24576,
            prefer_device="gpu",
            approx_gib=4.7,
            remote_lane="coding",
            reason=f"{tot_vram:.1f} GiB VRAM fits Qwen2.5-Coder-7B Q4_K_M",
        )

    if ram_gib >= 24.0:
        if eff_need == "uncensored":
            if ram_gib >= 30.0:
                return AutoModelProfile(
                    tier_class="high_ram_cpu",
                    need=eff_need,
                    repo_id="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
                    preferred_quants=("IQ4_XS", "Q4_K_M", "Q4_K_S"),
                    ctx_size=24576,
                    prefer_device="cpu-only" if tot_vram < 2.0 else "balanced",
                    approx_gib=29.8,
                    remote_lane="uncensored",
                    reason=f"{ram_gib:.1f} GiB RAM fits 35B-A3B MoE uncensored (~3B active/token on CPU)",
                )
            return AutoModelProfile(
                tier_class="high_ram_cpu",
                need=eff_need,
                repo_id="bartowski/mlabonne_Qwen3-8B-abliterated-GGUF",
                preferred_quants=("Q4_K_M", "Q4_K_S"),
                ctx_size=24576,
                prefer_device="cpu-only" if tot_vram < 2.0 else "balanced",
                approx_gib=5.0,
                remote_lane="uncensored",
                reason=f"{ram_gib:.1f} GiB RAM / {cores} cores fits Qwen3-8B abliterated smoothly",
            )
        return AutoModelProfile(
            tier_class="high_ram_cpu",
            need=eff_need,
            repo_id="unsloth/Qwen3-30B-A3B-GGUF",
            preferred_quants=("IQ4_XS", "Q4_K_M", "Q4_K_S"),
            ctx_size=24576,
            prefer_device="cpu-only" if tot_vram < 2.0 else "balanced",
            approx_gib=16.5,
            remote_lane="coding",
            reason=f"{ram_gib:.1f} GiB RAM fits Qwen3-30B-A3B MoE (~3B active/token: fast on CPU + strong coding)",
        )

    if ram_gib >= 6.0:
        if eff_need == "uncensored":
            return AutoModelProfile(
                tier_class="cpu_ram",
                need=eff_need,
                repo_id="bartowski/mlabonne_Qwen3-4B-abliterated-GGUF",
                preferred_quants=("Q4_K_M", "Q4_K_S"),
                ctx_size=16384,
                prefer_device="cpu-only" if tot_vram < 2.0 else "balanced",
                approx_gib=2.6,
                remote_lane="uncensored",
                reason=f"{ram_gib:.1f} GiB RAM / {cores} cores fits Qwen3-4B abliterated",
            )
        return AutoModelProfile(
            tier_class="cpu_ram",
            need=eff_need,
            repo_id="unsloth/Qwen3-4B-GGUF",
            preferred_quants=("Q4_K_M", "Q4_K_S"),
            ctx_size=16384,
            prefer_device="cpu-only" if tot_vram < 2.0 else "balanced",
            approx_gib=2.6,
            remote_lane="coding",
            reason=f"{ram_gib:.1f} GiB RAM / {cores} cores fits Qwen3-4B cleanly",
        )

    is_phone = bool(os.environ.get("TERMUX_VERSION") or "com.termux" in os.environ.get("PREFIX", ""))
    phone_note = " (phone/Termux: or use `/online online` NanoGPT to save battery/RAM)" if is_phone else ""
    return AutoModelProfile(
        tier_class="lightweight",
        need=eff_need,
        repo_id="unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        preferred_quants=("Q4_K_M", "Q4_0"),
        ctx_size=16384,
        prefer_device="cpu-only",
        approx_gib=1.0,
        remote_lane="coding",
        reason=f"low RAM ({ram_gib:.1f} GiB) fits 1.5B Coder lightweight (~1 GiB){phone_note}",
    )


def recommend_models_for_hardware(
    *,
    need: str = "coding",
    vram_info: VramInfo | None = _UNSET_VRAM,
    ram_bytes: int | None = None,
    physical_cores: int | None = None,
) -> list[str]:
    """Recommend local GGUF classes and complementary remote models for detected GPU/RAM/CPU + need."""
    info = detect_vram() if vram_info is _UNSET_VRAM else vram_info
    tot_vram = (info.total_bytes / (1024.0 ** 3)) if info is not None else 0.0
    free_vram = (info.free_bytes / (1024.0 ** 3)) if info is not None else 0.0
    ram_gib = (ram_bytes if ram_bytes is not None else detect_available_ram_bytes()) / (1024.0 ** 3)
    cores = max(1, int(physical_cores) if physical_cores is not None else detect_physical_cores())
    eff_need = (need or "coding").strip().lower()
    prof = select_auto_model_profile(
        need=eff_need,
        vram_info=info,
        ram_bytes=ram_bytes,
        physical_cores=cores,
    )

    lines = [
        f"Hardware: vram={free_vram:.1f}/{tot_vram:.1f} GiB | free_ram={ram_gib:.1f} GiB | cores={cores} | need={eff_need}",
        f"  Best Local Auto-Setup: {prof.repo_id} ({'/'.join(prof.preferred_quants[:2])}, ~{prof.approx_gib:.1f} GiB, -c {prof.ctx_size})",
        f"    -> {prof.reason} (run `gin --setup-models` or `/model setup {eff_need}`)",
    ]
    if 11.0 <= tot_vram < 20.0:
        if ram_gib >= 48.0 and "Mistral-5-Nano" not in prof.repo_id:
            lines.append(
                "  Flagship MoE option: nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF "
                "(MXFP4_MOE with --moe-cache-fit --fit-target 5120)"
            )
        if prof.prefer_device == "balanced":
            if eff_need in ("uncensored", "abliterated", "heretic", "unfiltered"):
                lines.append("  GPU-only fast alternative: bartowski/mlabonne_Qwen3-8B-abliterated-GGUF (Q4_K_M, ~5.0 GiB)")
            else:
                lines.append("  GPU-only fast alternative: unsloth/Qwen3-14B-GGUF (Q4_K_M, ~9.0 GiB)")
        elif eff_need in ("uncensored", "abliterated", "heretic", "unfiltered"):
            lines.append("  Hybrid MoE alternative: OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF (IQ4_XS/Q4_K_M with --n-cpu-moe)")
        else:
            lines.append("  Hybrid MoE alternative: unsloth/Qwen3-30B-A3B-GGUF (IQ4_XS/Q4_K_M with --n-cpu-moe)")

    from engine.remote import DEFAULT_LANE_MODELS

    if eff_need in ("tee", "private"):
        tee_m = DEFAULT_LANE_MODELS["tee"]
        lines.append(f"  Remote (TEE enclave): {tee_m['xl']} or {tee_m['xs']} (/online lane tee)")
    elif eff_need in ("uncensored", "abliterated", "heretic", "unfiltered"):
        unc_m = DEFAULT_LANE_MODELS["uncensored"]
        lines.append(f"  Remote (Uncensored): {unc_m['xs']} | {unc_m['xl']} (/online lane uncensored)")
    elif eff_need in ("vision", "multimodal"):
        lines.append("  Vision (/see): keep local mmproj-BF16 (--no-mmproj-offload) so screenshots stay private & $0")
    else:
        cod_m = DEFAULT_LANE_MODELS["coding"]
        lines.append(f"  Remote (Coding xl/Swarm): {cod_m['xl']} (xl) + {cod_m['xs']} (Swarm)")
    return lines


_DIFFUSION_GGUF_TOKENS = ("z_image", "z-image", "flux", "sdxl", "sd3", "t5xxl")


def alias_for_gguf(model_path: str | Path) -> str:
    """Derive a clean stable `--alias` identifier from a GGUF file path."""
    name = Path(os.path.expanduser(str(model_path))).name
    low = name.lower()
    if "mistral-5-nano" in low or "mistral_5_nano" in low:
        return "mistral-5-nano"
    stem = _SPLIT_GGUF_RE.sub(r"\1", name)
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-._").lower()
    return slug[:64] or "local-model"


def detect_total_ram_bytes() -> int:
    """Return total physical system RAM in bytes from /proc/meminfo, or 0 if unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return max(0, kb * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 0


def default_gguf_search_roots(home_dir: Path | None = None) -> tuple[Path, ...]:
    """Return standard local directories where downloaded GGUF weights live."""
    home = (home_dir or Path.home()).expanduser().resolve()
    return (
        home / ".cache" / "huggingface" / "hub",
        home / "models",
        home / "Downloads",
    )


def scan_local_gguf_paths(search_roots: Sequence[Path] | None = None) -> list[Path]:
    """Return deduplicated shard-1/single GGUF files under `search_roots`, largest first."""
    roots = tuple(search_roots) if search_roots is not None else default_gguf_search_roots()
    found: list[Path] = []
    seen_targets: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.gguf"):
                if "blobs" in p.parts or not p.is_file():
                    continue
                low = p.name.lower()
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


def scan_local_llm_ggufs(
    search_roots: Sequence[Path] | None = None,
    *,
    min_bytes: int = 512 * 1024 * 1024,
) -> list[LocalGgufInfo]:
    """List valid local LLM GGUF models with full multi-shard size and metadata."""
    out: list[LocalGgufInfo] = []
    for p in scan_local_gguf_paths(search_roots):
        low = p.name.lower()
        is_mmproj = "mmproj" in low
        is_diff = any(tok in low for tok in _DIFFUSION_GGUF_TOKENS)
        if is_mmproj or is_diff:
            continue
        try:
            with p.open("rb") as fh:
                if fh.read(4) != b"GGUF":
                    continue
        except OSError:
            continue
        shards = _resolve_gguf_shards(p)
        total_b = 0
        for sp in shards:
            try:
                total_b += sp.resolve().stat().st_size
            except OSError:
                pass
        if total_b <= 0:
            try:
                total_b = p.stat().st_size
            except OSError:
                total_b = 0
        if total_b < min_bytes:
            continue
        p_str = str(p)
        if "huggingface" in p_str:
            src_kind = "hf-cache"
        elif "/Downloads/" in p_str:
            src_kind = "downloads"
        elif "/models/" in p_str:
            src_kind = "models"
        else:
            src_kind = "custom"
        out.append(
            LocalGgufInfo(
                path=p,
                total_bytes=total_b,
                shards=max(1, len(shards)),
                alias=alias_for_gguf(p),
                source_kind=src_kind,
            )
        )
    out.sort(key=lambda item: item.total_bytes, reverse=True)
    return out


def match_local_gguf_for_repo(
    local_models: Sequence[LocalGgufInfo],
    repo_id: str,
    *,
    allow_existing_flagship: bool = False,
    total_ram_bytes: int | None = None,
) -> LocalGgufInfo | None:
    """Find an already-downloaded local GGUF matching `repo_id` (or capable local flagship)."""
    repo_tail = repo_id.split("/")[-1].lower()
    repo_slug = re.sub(r"-gguf$", "", repo_tail)
    repo_tokens = [tok for tok in re.split(r"[^a-z0-9]+", repo_slug) if len(tok) >= 2]

    for item in local_models:
        hay = f"{item.path} {item.alias}".lower()
        if repo_slug and repo_slug in hay:
            return item
        if len(repo_tokens) >= 2 and all(tok in hay for tok in repo_tokens[:3]):
            return item

    if allow_existing_flagship and local_models:
        tot_ram = total_ram_bytes if total_ram_bytes is not None else (detect_total_ram_bytes() or detect_available_ram_bytes())
        ram_gib = tot_ram / (1024.0 ** 3)
        for item in local_models:
            low = item.path.name.lower()
            if ("mistral-5-nano" in low or "mxfp4_moe" in low) and ram_gib >= 48.0:
                return item
            if ("qwen4" in low or "35b-a3b" in low or "30b-a3b" in low) and ram_gib >= 30.0:
                return item
        # Avoid re-downloading when any reasonably sized (>4 GiB) local LLM GGUF already fits hardware.
        for item in local_models:
            if item.total_bytes >= 4 * 1024**3 and item.total_gib <= max(20.0, ram_gib * 0.85):
                return item
    return None


def find_local_gguf(
    query: str,
    search_roots: Sequence[Path] | None = None,
    *,
    min_bytes: int = 512 * 1024 * 1024,
) -> LocalGgufInfo | None:
    """Resolve a 1-based index, filesystem path, or case-insensitive name substring to a local GGUF."""
    q = (query or "").strip()
    if not q:
        return None
    cand_p = Path(os.path.expanduser(q))
    if cand_p.is_file():
        total_b, _ = read_gguf_layout(cand_p)
        shards = _resolve_gguf_shards(cand_p)
        return LocalGgufInfo(
            path=cand_p,
            total_bytes=total_b or cand_p.stat().st_size,
            shards=max(1, len(shards)),
            alias=alias_for_gguf(cand_p),
            source_kind="custom",
        )
    items = scan_local_llm_ggufs(search_roots, min_bytes=min_bytes)
    if q.isdigit():
        idx = int(q)
        if 1 <= idx <= len(items):
            return items[idx - 1]
        return None
    q_low = q.lower()
    q_norm = re.sub(r"[^a-z0-9]+", "", q_low)
    exact = [m for m in items if m.alias.lower() == q_low or m.path.name.lower() == q_low]
    if exact:
        return exact[0]
    for m in items:
        hay = f"{m.path} {m.alias}".lower()
        if q_low in hay or (q_norm and q_norm in re.sub(r"[^a-z0-9]+", "", hay)):
            return m
    return None

