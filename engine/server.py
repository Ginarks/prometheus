"""Tracked llama-server lifecycle management, health checks, and tier switching."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import signal
import socket
import time
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from core.config import get_env_first
from core.state import AgentState, BASE_DIR
from engine.hardware import (
    VALID_SPEC_MODES,
    DynamicResourcePlan,
    allocate_dynamic_resources,
    alias_for_gguf,
    apply_cpu_only_flags,
    apply_cpu_threads_flag,
    apply_moe_offload_flag,
    apply_parallel_flags,
    apply_spec_mode_flags,
    compute_n_cpu_moe,
    normalize_spec_mode,
    read_gguf_layout,
)
from engine.router import TIER_MODELS, TIERS, get_tier_models, resolve_tier_name

VALID_PREFER_DEVICES = ("default", "balanced", "gpu", "cpu", "cpu-only")


def normalize_prefer_device(value: str | None) -> str:
    norm = (value or "default").strip().lower()
    if norm == "auto":
        return "balanced"
    if norm in ("cpu_only", "cpuonly"):
        return "cpu-only"
    return norm if norm in VALID_PREFER_DEVICES else "default"


def _extract_model_path(argv: list[str]) -> str:
    for i, tok in enumerate(argv):
        if tok in ("-m", "--model") and i + 1 < len(argv):
            return argv[i + 1].strip()
        for prefix in ("--model=", "-m="):
            if tok.startswith(prefix):
                return tok[len(prefix) :].strip()
    return ""


def _extract_alias(argv: Sequence[str]) -> str:
    for i, tok in enumerate(argv):
        if tok in ("-a", "--alias") and i + 1 < len(argv):
            return str(argv[i + 1]).strip()
        if tok.startswith("--alias="):
            return tok.split("=", 1)[1].strip()
    return ""


def _replace_or_strip_alias_and_cache_fit(argv: list[str], orig_model: str, target_model: str) -> list[str]:
    """Adjust --alias and remove stale --moe-cache-fit flags when -m switches to a different model."""
    out = list(argv)
    new_alias = alias_for_gguf(target_model)
    for i, tok in enumerate(out):
        if tok in ("-a", "--alias") and i + 1 < len(out):
            out[i + 1] = new_alias
            break
        if tok.startswith("--alias="):
            out[i] = f"--alias={new_alias}"
            break

    m_low = os.path.basename(target_model).lower()
    m_path = Path(os.path.expanduser(target_model))
    total_b = read_gguf_layout(m_path)[0] if m_path.is_file() else 0
    wants_cache_fit = (
        "mistral-5-nano" in m_low
        or "mxfp4_moe" in m_low
        or total_b >= 35 * 1024**3
    )
    if wants_cache_fit:
        return out

    cleaned: list[str] = []
    skip_next = False
    for tok in out:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--fit-target", "--load-mode", "-lm", "--moe-cache-mib", "--moe-cache-cpu-share"):
            skip_next = True
            continue
        if tok.startswith(("--fit-target=", "--load-mode=", "--moe-cache-mib=", "--moe-cache-cpu-share=")):
            continue
        if tok in ("--moe-cache-fit", "-cmoe", "--cpu-moe", "--no-mmproj"):
            continue
        cleaned.append(tok)
    if "-ngl" not in cleaned and "--n-gpu-layers" not in cleaned:
        cleaned.extend(["-ngl", "99"])
    return cleaned

DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"
DEFAULT_LOG_PATH = BASE_DIR / "data" / "llama-server.log"


class ServerError(RuntimeError):
    """Raised when llama-server fails to start, pass health checks, or switch tiers."""


def get_health_status(base_url: str, timeout: float = 2.0) -> str:
    """Return 'ready', 'loading' (HTTP 503 / Loading model), or 'unhealthy' for llama-server /health."""
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, headers={"User-Agent": "gintools/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return "unhealthy"
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if raw:
                try:
                    data = json.loads(raw)
                except ValueError:
                    return "ready"
                if isinstance(data, dict):
                    status = str(data.get("status", "")).strip().lower()
                    if status in ("loading", "loading model"):
                        return "loading"
                    if status in ("error", "unavailable"):
                        return "unhealthy"
            return "ready"
    except urllib.error.HTTPError as exc:
        if getattr(exc, "code", None) == 503:
            return "loading"
        return "unhealthy"
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return "unhealthy"


def check_health(base_url: str, timeout: float = 2.0) -> bool:
    """Return True when the llama-server /health endpoint reports ready (HTTP 200 OK)."""
    return get_health_status(base_url, timeout=timeout) == "ready"


def _safe_int(val: Any) -> int:
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def fetch_server_model_info(base_url: str, timeout: float = 1.5) -> dict[str, Any]:
    """Query /v1/models (with /props fallback) for live model id, n_ctx, n_params, and ftype."""
    info: dict[str, Any] = {"id": "", "n_ctx": 0, "n_params": 0, "ftype": ""}
    base = base_url.rstrip("/")
    req = urllib.request.Request(base + "/v1/models", headers={"User-Agent": "gintools/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = data.get("data") or []
        if items and isinstance(items[0], dict):
            item0 = items[0]
            info["id"] = str(item0.get("id") or "")
            meta = item0.get("meta") if isinstance(item0.get("meta"), dict) else {}
            info["n_ctx"] = _safe_int(meta.get("n_ctx") or meta.get("n_ctx_train") or item0.get("n_ctx"))
            info["n_params"] = _safe_int(meta.get("n_params"))
            info["ftype"] = str(meta.get("ftype") or meta.get("quantization") or "")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
        pass

    if not info["id"] or not info["n_ctx"]:
        req_p = urllib.request.Request(base + "/props", headers={"User-Agent": "gintools/2.0"})
        try:
            with urllib.request.urlopen(req_p, timeout=timeout) as resp:
                pdata = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(pdata, dict):
                if not info["id"]:
                    info["id"] = str(
                        pdata.get("model_alias")
                        or (os.path.basename(str(pdata.get("model_path") or "")) if pdata.get("model_path") else "")
                    )
                if not info["n_ctx"]:
                    dgs = pdata.get("default_generation_settings")
                    if isinstance(dgs, dict):
                        info["n_ctx"] = _safe_int(dgs.get("n_ctx"))
                    if not info["n_ctx"]:
                        info["n_ctx"] = _safe_int(pdata.get("n_ctx"))
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
            pass

    return info


def fetch_server_model(base_url: str, timeout: float = 1.5) -> str:
    """Query /v1/models and return the first advertised model id, or empty string."""
    return str(fetch_server_model_info(base_url, timeout=timeout).get("id") or "")


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_process(
    proc: subprocess.Popen[Any] | None = None,
    pid: int | None = None,
    timeout: float = 5.0,
) -> bool:
    """Gracefully stop a tracked Popen or PID (SIGTERM -> wait -> SIGKILL)."""
    wait_s = max(0.05, float(timeout))

    if proc is not None:
        if proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            try:
                proc.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    return True
                except PermissionError:
                    return False
                try:
                    proc.wait(timeout=max(1.0, wait_s))
                except subprocess.TimeoutExpired:
                    pass
        return True

    if pid is not None and pid > 0:
        if pid == os.getpid():
            return False
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False

        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                waited_pid, _ = os.waitpid(pid, os.WNOHANG)
                if waited_pid == pid:
                    return True
            except ChildProcessError:
                pass
            if not _is_pid_alive(pid):
                return True
            time.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

        try:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, ProcessLookupError):
            pass
        return True

    return False


def _local_host_port(base_url: str) -> tuple[str, int] | None:
    try:
        parsed = urllib.parse.urlparse(base_url)
    except ValueError:
        return None
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return ("127.0.0.1" if host == "0.0.0.0" else host, int(port))


def _is_local_port_open(host: str, port: int, timeout: float = 0.08) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _find_llama_pids_on_port(port: int) -> list[int]:
    """Find local llama-server PIDs owned by current user listening on TCP `port` via /proc."""
    target_hex = f":{int(port):04X}"
    inodes: set[str] = set()
    for net_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(net_file).read_text(encoding="utf-8", errors="ignore").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            cols = line.split()
            if len(cols) >= 10 and cols[3] == "0A" and cols[1].upper().endswith(target_hex):
                inodes.add(cols[9])
    if not inodes:
        return []

    targets = {f"socket:[{ino}]" for ino in inodes}
    my_uid = os.getuid() if hasattr(os, "getuid") else None
    matched: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            if my_uid is not None and entry.stat().st_uid != my_uid:
                continue
            cmd_raw = (entry / "cmdline").read_bytes()
            if not cmd_raw:
                continue
            exe_name = Path(cmd_raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")).name.lower()
            if "llama-server" not in exe_name:
                continue
            fd_dir = entry / "fd"
            for fd in fd_dir.iterdir():
                try:
                    if os.readlink(fd) in targets:
                        matched.append(pid)
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return matched


def _read_proc_starttime(pid: int) -> str:
    """Return Linux /proc/<pid>/stat starttime tick field to detect PID reuse, or ''."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    idx = raw.rfind(")")
    if idx == -1:
        return ""
    fields = raw[idx + 1 :].split()
    # Field 22 in /proc/<pid>/stat is index 19 after ') ' (which ends field 2 'comm').
    return fields[19] if len(fields) > 19 else ""


def _is_pid_owned_llama(
    pid: int | None,
    *,
    expected_uid: int | None = None,
    expected_starttime: str = "",
) -> bool:
    """Return True if PID is alive, owned by current user, matches starttime, and runs llama-server."""
    if pid is None or int(pid) <= 0 or int(pid) == os.getpid():
        return False
    pid_i = int(pid)
    if not _is_pid_alive(pid_i):
        return False
    proc_dir = Path(f"/proc/{pid_i}")
    if not proc_dir.is_dir():
        return False
    try:
        uid = os.getuid() if hasattr(os, "getuid") else None
        target_uid = uid if expected_uid is None else expected_uid
        if target_uid is not None and proc_dir.stat().st_uid != target_uid:
            return False
        cmd_raw = (proc_dir / "cmdline").read_bytes()
        if not cmd_raw:
            return False
        exe_name = Path(cmd_raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")).name.lower()
        if "llama-server" not in exe_name:
            return False
        if expected_starttime:
            cur_start = _read_proc_starttime(pid_i)
            if cur_start and cur_start != expected_starttime:
                return False
        return True
    except OSError:
        return False


def _stop_local_llama_on_port(host: str, port: int, timeout: float = 5.0) -> bool:
    """Stop any orphaned local llama-server listening on host:port so port and VRAM are freed."""
    pids = _find_llama_pids_on_port(port)
    if not pids:
        return False
    for pid in pids:
        stop_process(pid=pid, timeout=timeout)
    deadline = time.monotonic() + min(2.0, max(0.2, float(timeout)))
    while _is_local_port_open(host, port) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _is_local_port_open(host, port)


class LlamaServerManager:
    """Manages a single tracked llama-server subprocess and tier switching."""

    def __init__(
        self,
        base_url: str | None = None,
        start_timeout: float | None = None,
        stop_timeout: float = 5.0,
        poll_interval: float = 0.25,
        log_path: str | os.PathLike[str] | None = None,
        tier_models: dict[str, str] | None = None,
        tier_cmds: dict[str, str | list[str]] | None = None,
    ) -> None:
        env_url = get_env_first("GIN_LLM_URL", "GIN_LLAMA_SERVER_URL", default=DEFAULT_LLAMA_URL)
        self.base_url = (base_url or env_url or DEFAULT_LLAMA_URL).rstrip("/")

        if start_timeout is None:
            try:
                env_timeout = float(get_env_first("GIN_LLM_START_TIMEOUT", "GIN_LLAMA_START_TIMEOUT", default="120"))
            except ValueError:
                env_timeout = 120.0
            self.start_timeout = max(0.05, env_timeout)
        else:
            self.start_timeout = max(0.05, float(start_timeout))

        self.stop_timeout = max(0.05, float(stop_timeout))
        self.poll_interval = max(0.01, float(poll_interval))
        self.log_path = Path(log_path).expanduser() if log_path else DEFAULT_LOG_PATH
        self.pid_path = self.log_path.with_suffix(".pid")
        self._explicit_tier_models = dict(tier_models) if tier_models else None
        self.tier_models = get_tier_models(tier_models)
        self.tier_cmds = dict(tier_cmds or {})
        self._proc: subprocess.Popen[Any] | None = None
        self._owned_pids: set[int] = set()
        self._external_adopted: bool = False
        self._lock = threading.RLock()
        self._active_prefer: str = "default"
        self._active_spec: str = "default"
        try:
            env_par = int(get_env_first("GIN_LLM_PARALLEL", default="1") or "1")
        except ValueError:
            env_par = 1
        self._parallel_slots: int = max(1, min(8, env_par))
        self._active_parallel: int = 1
        self.last_moe_note: str = ""
        self.last_spec_note: str = ""
        self.last_resource_note: str = ""
        self.live_model_info: dict[str, Any] = {}
        self.live_n_ctx: int = 0

    def refresh_tier_models(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        """Reload tier->model paths from environment overrides after `.env` changes."""
        if overrides is not None:
            self._explicit_tier_models = dict(overrides) if overrides else None
        self.tier_models = get_tier_models(self._explicit_tier_models)
        return dict(self.tier_models)

    def probe_live_model(
        self,
        state: AgentState | None = None,
        *,
        timeout: float = 0.6,
    ) -> dict[str, Any]:
        """Inspect live /v1/models (/props) when healthy and sync non-destructively into state."""
        if get_health_status(self.base_url, timeout=timeout) != "ready":
            return {}
        info = fetch_server_model_info(self.base_url, timeout=timeout)
        if not info.get("id") and not info.get("n_ctx"):
            return {}
        self.live_model_info = info
        if int(info.get("n_ctx") or 0) > 0:
            self.live_n_ctx = int(info["n_ctx"])
        if state is not None and info.get("id") and not state.active_server_model:
            state.active_server_model = str(info["id"])
        return dict(info)

    @property
    def parallel_slots(self) -> int:
        return self._parallel_slots

    def set_parallel_slots(self, slots: int) -> int:
        """Set desired concurrent llama-server `--parallel` slots (restarts lazily if > active)."""
        with self._lock:
            self._parallel_slots = max(1, min(8, int(slots)))
            return self._parallel_slots

    def allocate_for_workload(
        self,
        state: AgentState,
        tier: str,
        *,
        desired_workers: int = 1,
    ) -> DynamicResourcePlan:
        """Probe live CPU/RAM/VRAM and tune `parallel_slots` dynamically for the next launch."""
        with self._lock:
            norm_tier = resolve_tier_name(tier) if tier not in TIERS else tier
            model_path = self.tier_models.get(norm_tier or "caveman", "")
            prefer = normalize_prefer_device(getattr(state, "prefer_device", "default"))
            base_argv: list[str] = []
            try:
                base_argv = self.build_tier_command(
                    norm_tier or "caveman",
                    prefer=prefer,
                    spec_mode=normalize_spec_mode(getattr(state, "spec_mode", "default")),
                    parallel_slots=1,
                )
            except Exception:
                base_argv = []
            plan = allocate_dynamic_resources(
                desired_workers=desired_workers,
                model_path=model_path,
                argv=base_argv,
                prefer=prefer,
                max_slots=max(4, int(desired_workers)),
            )
            self._parallel_slots = plan.parallel_slots
            self.last_resource_note = plan.note
            return plan

    @property
    def active_pid(self) -> int | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc.pid
        return None

    def check_health(self, timeout: float = 2.0) -> bool:
        return check_health(self.base_url, timeout=timeout)

    def build_tier_command(
        self,
        tier: str,
        prefer: str = "default",
        spec_mode: str = "default",
        parallel_slots: int | None = None,
    ) -> list[str]:
        """Build the llama-server argv for the requested tier."""
        norm_tier = resolve_tier_name(tier) if tier not in TIERS else tier
        if norm_tier not in TIERS:
            raise ValueError(f"Unknown tier: {tier!r}")

        target_model = self.tier_models[norm_tier]
        explicit_cmd = self.tier_cmds.get(norm_tier)
        env_tier_cmd = get_env_first(
            f"GIN_LLM_CMD_{norm_tier.upper()}",
            f"GIN_LLAMA_CMD_{norm_tier.upper()}",
        )
        env_base_cmd = get_env_first("GIN_LLM_CMD", "GIN_LLAMA_CMD")

        if explicit_cmd is not None:
            argv = list(explicit_cmd) if isinstance(explicit_cmd, list) else shlex.split(explicit_cmd)
            has_tier_override = True
        elif env_tier_cmd:
            argv = shlex.split(env_tier_cmd)
            has_tier_override = True
        elif env_base_cmd:
            argv = shlex.split(env_base_cmd)
            has_tier_override = False
        else:
            raise ServerError(f"No llama-server command configured for tier '{norm_tier}'")

        if not argv:
            raise ServerError(f"Empty llama-server command for tier '{norm_tier}'")

        if not has_tier_override:
            orig_model = _extract_model_path(argv)
            replaced = False
            for flag in ("-m", "--model"):
                if flag in argv:
                    idx = argv.index(flag)
                    if idx + 1 < len(argv):
                        argv[idx + 1] = target_model
                        replaced = True
                        break
            if not replaced:
                argv.extend(["-m", target_model])
            if (
                orig_model
                and os.path.basename(orig_model) != os.path.basename(target_model)
            ):
                argv = _replace_or_strip_alias_and_cache_fit(argv, orig_model, target_model)

        has_no_mmproj = "--no-mmproj" in argv
        mmproj_path = os.path.expanduser(get_env_first("GIN_VISION_PROJECTOR", "GIN_MMPROJ"))
        if not has_no_mmproj and mmproj_path and os.path.isfile(mmproj_path) and "--mmproj" not in argv:
            argv.extend(["--mmproj", mmproj_path])

        no_offload = get_env_first("GIN_VISION_NO_OFFLOAD", "GIN_MMPROJ_NO_OFFLOAD").lower()
        if not has_no_mmproj and "--mmproj" in argv and no_offload in ("1", "true", "yes", "on") and "--no-mmproj-offload" not in argv:
            argv.append("--no-mmproj-offload")

        eff_parallel = self._parallel_slots if parallel_slots is None else max(1, int(parallel_slots))
        if eff_parallel > 1:
            argv = apply_parallel_flags(argv, eff_parallel)

        mode = normalize_prefer_device(prefer)
        uses_cache_fit = any(
            tok in ("--moe-cache-fit", "--fit-target") or tok.startswith("--fit-target=")
            for tok in argv
        )
        self.last_moe_note = ""
        if mode == "cpu-only":
            argv = apply_cpu_only_flags(argv)
            self.last_moe_note = "cpu-only: -dev none -ngl 0 (zero GPU offload)"
        elif uses_cache_fit:
            self.last_moe_note = "moe-cache-fit"
        elif mode != "default" or eff_parallel > 1:
            model_path = _extract_model_path(argv) or target_model
            calc_mode = "balanced" if mode == "default" else mode
            n_cpu, note = compute_n_cpu_moe(model_path, argv, prefer=calc_mode)
            self.last_moe_note = note
            if n_cpu is not None:
                argv = apply_moe_offload_flag(argv, n_cpu)

        spec = normalize_spec_mode(spec_mode)
        self.last_spec_note = "" if spec == "default" else f"spec={spec}"
        if spec != "default":
            argv = apply_spec_mode_flags(argv, spec)

        return argv

    def _write_pid_record(self, pid: int, port: int | None = None) -> None:
        try:
            self.pid_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "pid": int(pid),
                "uid": os.getuid() if hasattr(os, "getuid") else None,
                "port": int(port) if port is not None else None,
                "starttime": _read_proc_starttime(int(pid)),
            }
            self.pid_path.write_text(json.dumps(rec), encoding="utf-8")
        except OSError:
            pass

    def _clear_pid_record(self) -> None:
        try:
            self.pid_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _read_pid_record(self) -> dict[str, Any] | None:
        try:
            raw = self.pid_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if not raw:
            return None
        if raw.isdigit():
            return {"pid": int(raw), "uid": None, "port": None, "starttime": ""}
        try:
            obj = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(obj, dict) or not obj.get("pid"):
            return None
        try:
            pid = int(obj["pid"])
        except (TypeError, ValueError):
            return None
        return {
            "pid": pid,
            "uid": obj.get("uid"),
            "port": obj.get("port"),
            "starttime": str(obj.get("starttime") or ""),
        }

    def _is_managed_orphan_on_port(self, port: int) -> bool:
        """Return True only when an existing process on `port` is a prometheus-owned child or orphan."""
        rec = self._read_pid_record()
        if rec is None:
            return False
        pid = int(rec["pid"])
        rec_port = rec.get("port")
        if rec_port is not None and int(rec_port) != int(port):
            return False
        live_pids = _find_llama_pids_on_port(port)
        if pid in self._owned_pids:
            return True
        if Path(f"/proc/{pid}").exists():
            if _is_pid_owned_llama(
                pid,
                expected_uid=rec.get("uid"),
                expected_starttime=str(rec.get("starttime") or ""),
            ) and pid in live_pids:
                return True
            self._clear_pid_record()
            return False
        if pid in live_pids:
            return True
        self._clear_pid_record()
        return False

    def stop(self, state: AgentState | None = None, timeout: float | None = None) -> bool:
        """Stop a prometheus-managed llama-server process; preserve unmanaged external servers."""
        with self._lock:
            proc = self._proc
            if self._external_adopted and proc is None:
                self._external_adopted = False
                self._active_prefer = "default"
                self._active_spec = "default"
                self._active_parallel = 1
                self.last_moe_note = ""
                self.last_spec_note = ""
                if state is not None:
                    state.active_server_pid = None
                    state.active_server_model = ""
                return False

            pid = state.active_server_pid if state is not None else None
            if proc is not None and pid is None:
                pid = proc.pid

            can_stop_pid = (
                proc is None
                and pid is not None
                and (pid in self._owned_pids or _is_pid_owned_llama(pid))
            )
            stopped = (
                stop_process(
                    proc=proc,
                    pid=pid if can_stop_pid else None,
                    timeout=self.stop_timeout if timeout is None else timeout,
                )
                if (proc is not None or can_stop_pid)
                else False
            )
            if pid is not None:
                self._owned_pids.discard(int(pid))
            if proc is not None or can_stop_pid:
                self._clear_pid_record()
            self._proc = None
            self._external_adopted = False
            self._active_prefer = "default"
            self._active_spec = "default"
            self._active_parallel = 1
            self.last_moe_note = ""
            self.last_spec_note = ""
            if state is not None:
                state.active_server_pid = None
                state.active_server_model = ""
            return stopped

    def _model_matches_tier(self, candidate: str, norm_tier: str, target_model: str) -> bool:
        """Return True when `candidate` (path, basename, or advertised --alias) matches `norm_tier`."""
        cand = (candidate or "").strip()
        if not cand:
            return False
        if cand == target_model:
            return True
        c_base = os.path.basename(cand)
        t_base = os.path.basename(target_model)
        if c_base and t_base and c_base == t_base:
            return True
        resolved = resolve_tier_name(cand, tier_models=self.tier_models)
        if resolved == norm_tier:
            return True
        try:
            argv = self.build_tier_command(norm_tier)
            alias = _extract_alias(argv)
            if alias and cand.lower() == alias.lower():
                return True
        except Exception:
            pass
        return bool(alias_for_gguf(target_model).lower() == cand.lower())

    def _is_active_healthy(self, state: AgentState, tier: str, target_model: str) -> bool:
        if self._external_adopted and self._proc is None:
            return self.check_health()
        if not self._model_matches_tier(state.active_server_model, tier, target_model):
            return False
        want_prefer = normalize_prefer_device(getattr(state, "prefer_device", "default"))
        if want_prefer != self._active_prefer:
            return False
        want_spec = normalize_spec_mode(getattr(state, "spec_mode", "default"))
        if want_spec != self._active_spec:
            return False
        if self._parallel_slots > self._active_parallel:
            return False
        if self._proc is not None:
            if self._proc.poll() is not None:
                return False
        elif not _is_pid_alive(state.active_server_pid):
            return False
        return self.check_health()

    def _wait_while_loading(self, host_port: tuple[str, int] | None = None) -> bool:
        """If an already-open llama-server reports HTTP 503 'Loading model', wait up to start_timeout."""
        if get_health_status(self.base_url, timeout=1.5) != "loading":
            return False
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if host_port is not None and not _is_local_port_open(host_port[0], host_port[1]):
                return False
            st = get_health_status(self.base_url, timeout=1.5)
            if st == "ready":
                return True
            if st != "loading":
                return False
            time.sleep(min(self.poll_interval, max(0.01, deadline - time.monotonic())))
        return get_health_status(self.base_url, timeout=1.5) == "ready"

    def ensure_tier(self, state: AgentState, tier: str) -> str:
        """Ensure the requested tier is running and healthy, updating state or recording failure."""
        with self._lock:
            norm_tier = resolve_tier_name(tier) if tier not in TIERS else tier
            if norm_tier not in TIERS:
                raise ValueError(f"Unknown tier: {tier!r}")

            if norm_tier in state.failed_tiers:
                raise ServerError(f"Tier '{norm_tier}' already failed in this turn; refusing retry")

            target_model = self.tier_models[norm_tier]
            if self._is_active_healthy(state, norm_tier, target_model):
                return state.active_server_model

            has_managed_cmd = bool(
                self.tier_cmds.get(norm_tier) is not None
                or get_env_first(
                    f"GIN_LLM_CMD_{norm_tier.upper()}",
                    f"GIN_LLAMA_CMD_{norm_tier.upper()}",
                    "GIN_LLM_CMD",
                    "GIN_LLAMA_CMD",
                )
            )
            if not has_managed_cmd:
                self._wait_while_loading()
                advertised = fetch_server_model(self.base_url, timeout=1.0)
                if advertised:
                    info = fetch_server_model_info(self.base_url, timeout=0.5)
                    self._external_adopted = True
                    self.live_model_info = info if info.get("id") else {"id": advertised, "n_ctx": int(info.get("n_ctx") or 0)}
                    if int(info.get("n_ctx") or 0) > 0:
                        self.live_n_ctx = int(info["n_ctx"])
                    state.active_server_pid = None
                    state.active_server_model = advertised
                    return state.active_server_model

            if self._external_adopted:
                self._external_adopted = False
            self.stop(state)

            prefer = normalize_prefer_device(getattr(state, "prefer_device", "default"))
            spec_mode = normalize_spec_mode(getattr(state, "spec_mode", "default"))
            host_port = _local_host_port(self.base_url)
            try:
                if host_port is not None and _is_local_port_open(host_port[0], host_port[1]):
                    self._wait_while_loading(host_port)
                    advertised = fetch_server_model(self.base_url, timeout=1.5)
                    h_status = get_health_status(self.base_url, timeout=1.5)
                    if h_status == "loading":
                        self._wait_while_loading(host_port)
                        advertised = advertised or fetch_server_model(self.base_url, timeout=1.5)
                        h_status = get_health_status(self.base_url, timeout=1.5)
                    is_orphan = self._is_managed_orphan_on_port(host_port[1])
                    if not is_orphan:
                        if advertised or h_status == "ready":
                            self._external_adopted = True
                            info = fetch_server_model_info(self.base_url, timeout=1.5) if (advertised or h_status == "ready") else {}
                            if advertised and not info.get("id"):
                                info["id"] = advertised
                            if info:
                                self.live_model_info = info
                                if int(info.get("n_ctx") or 0) > 0:
                                    self.live_n_ctx = int(info["n_ctx"])
                            state.active_server_pid = None
                            state.active_server_model = advertised or target_model
                            self._active_prefer = prefer
                            self._active_spec = spec_mode
                            self._active_parallel = 1
                            return state.active_server_model
                        raise ServerError(
                            f"Port {host_port[1]} on {host_port[0]} is already in use; "
                            f"stop the existing server before switching to '{norm_tier}'"
                        )

                    same_tier = bool(
                        advertised and self._model_matches_tier(advertised, norm_tier, target_model)
                    )
                    if same_tier and prefer == "default" and spec_mode == "default" and self._parallel_slots <= 1:
                        state.active_server_pid = None
                        state.active_server_model = advertised
                        self._active_prefer = prefer
                        self._active_spec = spec_mode
                        self._active_parallel = 1
                        return state.active_server_model
                    _stop_local_llama_on_port(host_port[0], host_port[1], timeout=self.stop_timeout)
                    self._clear_pid_record()

                    for _ in range(3):
                        if not _is_local_port_open(host_port[0], host_port[1]):
                            break
                        time.sleep(0.2)
                    if _is_local_port_open(host_port[0], host_port[1]):
                        raise ServerError(
                            f"Port {host_port[1]} on {host_port[0]} is already in use; "
                            f"stop the existing server before switching to '{norm_tier}'"
                        )

                argv = self.build_tier_command(
                    norm_tier,
                    prefer=prefer,
                    spec_mode=spec_mode,
                    parallel_slots=self._parallel_slots,
                )
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as log_f:
                    if self.last_moe_note or self.last_spec_note or self._parallel_slots > 1:
                        meta = " | ".join(
                            p
                            for p in (
                                f"prefer={prefer} ({self.last_moe_note})" if self.last_moe_note else "",
                                self.last_spec_note,
                                f"parallel={self._parallel_slots}" if self._parallel_slots > 1 else "",
                            )
                            if p
                        )
                        log_f.write(f"[gintools] {meta}\n")
                        log_f.flush()
                    proc = subprocess.Popen(
                        argv,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                self._proc = proc
                self._owned_pids.add(int(proc.pid))
                self._external_adopted = False
                self._write_pid_record(int(proc.pid), port=host_port[1] if host_port else None)
                state.active_server_pid = proc.pid

                deadline = time.monotonic() + self.start_timeout
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        raise ServerError(
                            f"llama-server exited early (exit code {rc}) for tier '{norm_tier}'"
                        )
                    if self.check_health():
                        state.active_server_pid = proc.pid
                        state.active_server_model = target_model
                        self._active_prefer = prefer
                        self._active_spec = spec_mode
                        self._active_parallel = self._parallel_slots
                        return state.active_server_model
                    if time.monotonic() >= deadline:
                        raise ServerError(
                            f"llama-server health check timed out after {self.start_timeout:.1f}s "
                            f"for tier '{norm_tier}' ({self.base_url})"
                        )
                    time.sleep(min(self.poll_interval, max(0.01, deadline - time.monotonic())))
            except Exception as exc:
                self.stop(state)
                state.failed_tiers.add(norm_tier)
                if isinstance(exc, ServerError):
                    raise
                raise ServerError(f"Failed to start llama-server for tier '{norm_tier}': {exc}") from exc
