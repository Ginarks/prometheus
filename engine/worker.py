"""Non-blocking background TaskWorker and thread-safe shell ApprovalQueue."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import traceback
from typing import Any

from engine.events import EventBus


@dataclass
class BackgroundTask:
    """Handle for a non-blocking subprocess launched by `BackgroundTaskManager`."""

    task_id: str
    cmd: str
    log_path: Path
    gpu: bool = False
    status: str = "queued"  # queued | running | done | failed | killed
    rc: int | None = None
    started_at: float = 0.0
    ended_at: float = 0.0
    proc: subprocess.Popen[bytes] | None = None
    done_event: threading.Event = field(default_factory=threading.Event)

    @property
    def elapsed_s(self) -> float:
        if self.started_at <= 0.0:
            return 0.0
        end = self.ended_at if self.ended_at > 0.0 else time.monotonic()
        return max(0.0, end - self.started_at)


class BackgroundTaskManager:
    """Non-blocking subprocess runner with reactive `EventBus` completion + optional GPU lock.

    - Streams stdout/stderr to `/tmp/gin_tasks/<task_id>.log` (zero memory blowup).
    - Waits up to `wait_ms` synchronously: fast commands return inline; slow ones return
      `{task_id, status: "running", log_path}` so Prometheus keeps working in parallel!
    - Heavy GPU tasks (`gpu=True`) serialize cleanly on a single VRAM lock so 16 GiB cards
      never OOM, while CPU jobs (Blender, tests, downloads, edits) run concurrently.
    - Emits `task_done` on `EventBus` immediately on exit so Prometheus wakes reactively.
    """

    def __init__(
        self,
        event_bus: EventBus | None = None,
        *,
        log_dir: Path | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.log_dir = Path(log_dir) if log_dir is not None else Path("/tmp/gin_tasks")
        self._lock = threading.Lock()
        self._gpu_sem = threading.Semaphore(1)
        self._tasks: dict[str, BackgroundTask] = {}
        self._seq = 0

    def start_cmd(
        self,
        cmd: str | list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        gpu: bool = False,
        wait_ms: int = 10000,
    ) -> dict[str, Any]:
        """Launch a command; return immediately if still running after `wait_ms`."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._seq += 1
            tid = f"task-{self._seq}"
            cmd_str = cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd)
            log_p = self.log_dir / f"{tid}.log"
            task = BackgroundTask(task_id=tid, cmd=cmd_str, log_path=log_p, gpu=bool(gpu))
            self._tasks[tid] = task

        t = threading.Thread(
            target=self._run_task,
            args=(task, cmd, cwd, env),
            name=f"gin-bg-{tid}",
            daemon=True,
        )
        t.start()
        if wait_ms > 0:
            task.done_event.wait(timeout=wait_ms / 1000.0)
        return self.status(tid)

    def _run_task(
        self,
        task: BackgroundTask,
        cmd: str | list[str],
        cwd: str | Path | None,
        env: dict[str, str] | None,
    ) -> None:
        acquired = False
        try:
            if task.gpu:
                self._gpu_sem.acquire()
                acquired = True
            with self._lock:
                if task.status == "killed":
                    return
                task.status = "running"
                task.started_at = time.monotonic()
            with task.log_path.open("wb") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    shell=isinstance(cmd, str),
                    cwd=str(cwd) if cwd is not None else None,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
                with self._lock:
                    task.proc = proc
                rc = proc.wait()
            with self._lock:
                task.rc = int(rc)
                task.ended_at = time.monotonic()
                if task.status != "killed":
                    task.status = "done" if rc == 0 else "failed"
        except Exception as exc:
            with task.log_path.open("ab") as log_f:
                log_f.write(f"\n[bg_error] {exc}\n".encode("utf-8", errors="ignore"))
            with self._lock:
                task.rc = -1
                task.ended_at = time.monotonic()
                if task.status != "killed":
                    task.status = "failed"
        finally:
            with self._lock:
                proc_ref = task.proc
                task.proc = None
            if proc_ref is not None and proc_ref.stdin is not None:
                try:
                    proc_ref.stdin.close()
                except Exception:
                    pass
            if acquired:
                self._gpu_sem.release()
            task.done_event.set()
            if self.event_bus is not None:
                self.event_bus.emit(
                    "task_done",
                    f"Background {task.task_id} {task.status} (rc={task.rc}, {task.elapsed_s:.1f}s): {task.cmd[:80]}",
                    task_id=task.task_id,
                    status=task.status,
                    rc=task.rc,
                    log_path=str(task.log_path),
                    tail=self._read_tail(task.log_path, max_bytes=1200),
                )

    @staticmethod
    def _read_tail(path: Path, max_bytes: int = 2400) -> str:
        if not path.is_file():
            return ""
        try:
            raw = path.read_bytes()
            if len(raw) > max_bytes:
                raw = raw[-max_bytes:]
            return raw.decode("utf-8", errors="replace")
        except Exception:
            return ""

    def status(self, task_id: str, *, tail_bytes: int = 2400) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return {"ok": False, "error": f"Unknown task_id: {task_id}"}
        from gintools.term_links import term_link

        return {
            "ok": True,
            "task_id": task.task_id,
            "status": task.status,
            "rc": task.rc,
            "gpu": task.gpu,
            "elapsed_s": round(task.elapsed_s, 2),
            "cmd": task.cmd,
            "log_path": str(task.log_path),
            "log_link": term_link(task.log_path.name, task.log_path),
            "tail": self._read_tail(task.log_path, max_bytes=tail_bytes),
        }

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._tasks.keys())
        return [self.status(tid, tail_bytes=200) for tid in ids]

    def kill(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return {"ok": False, "error": f"Unknown task_id: {task_id}"}
            task.status = "killed"
            proc = task.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        task.ended_at = time.monotonic()
        task.done_event.set()
        return self.status(task_id, tail_bytes=400)

    def send_input(self, task_id: str, text: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
            proc = task.proc if task is not None else None
        if task is None or proc is None or proc.stdin is None or proc.poll() is not None:
            return {"ok": False, "error": f"Task {task_id} is not running or has no stdin"}
        try:
            proc.stdin.write(text.encode("utf-8"))
            proc.stdin.flush()
            return {"ok": True, "task_id": task_id, "sent_bytes": len(text)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def drain_completed(self) -> list[dict[str, Any]]:
        """Return and mark-seen every completed/failed/killed task notification since last drain."""
        with self._lock:
            seen = getattr(self, "_seen_done", set())
            done_ids = [
                tid for tid, t in self._tasks.items()
                if t.status in ("done", "failed", "killed") and tid not in seen
            ]
            seen.update(done_ids)
            self._seen_done = seen
        return [self.status(tid, tail_bytes=800) for tid in done_ids]


_GPU_CMD_HINTS = ("hunyuan3d_cli", "sd-cli", "stable-diffusion", "comfyui", "torch")


def _get_bg_manager(state: Any) -> BackgroundTaskManager:
    mgr = getattr(state, "bg_tasks", None) if state is not None else None
    if isinstance(mgr, BackgroundTaskManager):
        return mgr
    bus = getattr(state, "event_bus", None) if state is not None else None
    mgr = BackgroundTaskManager(event_bus=bus)
    if state is not None:
        try:
            state.bg_tasks = mgr
        except Exception:
            pass
    return mgr


def dispatch_native_bg_task(
    text: str,
    *,
    state: Any = None,
    cwd: str | Path | None = None,
) -> str | None:
    """Handle `[tool] bg_run <cmd> [| gpu=1,wait_ms=4000]` and `[tool] task list|status|kill|send|drain`."""
    stripped = (text or "").strip()
    low = stripped.lower()
    if low == "[tool] bg_run":
        return "error: usage: bg_run <shell command> [| gpu=0|1,wait_ms=5000]"
    if low.startswith("[tool] bg_run "):
        raw = stripped[len("[tool] bg_run ") :].strip()
        opts: dict[str, str] = {}
        if "|" in raw:
            cmd_part, opt_part = raw.rsplit("|", 1)
            if "=" in opt_part and not any(tok in opt_part for tok in ("&&", "||", ";")):
                raw = cmd_part.strip()
                for kv in opt_part.split(","):
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        opts[k.strip().lower()] = v.strip()
        gpu = opts.get("gpu", "").lower() in ("1", "true", "yes") or any(h in raw.lower() for h in _GPU_CMD_HINTS)
        wait_ms = max(0, min(30000, int(opts.get("wait_ms", "4000") or 4000)))
        mgr = _get_bg_manager(state)
        st = mgr.start_cmd(raw, cwd=cwd, gpu=gpu, wait_ms=wait_ms)
        g_tag = " [GPU-LOCK]" if gpu else ""
        tail = (st.get("tail") or "").strip()
        tail_s = f"\n{tail[-600:]}" if tail else ""
        return (
            f"[bg] {st['task_id']} status={st['status']} rc={st['rc']} "
            f"elapsed={st['elapsed_s']}s{g_tag} log={st['log_link']}{tail_s}"
        )

    if low == "[tool] task" or low.startswith("[tool] task "):
        arg = stripped[len("[tool] task") :].strip()
        mgr = _get_bg_manager(state)
        parts = arg.split(None, 2)
        act = parts[0].lower() if parts else "list"
        if act in ("ls", "list"):
            rows = mgr.list_tasks()
            if not rows:
                return "[task] (no background tasks)"
            lines = [f"[task] {len(rows)} background task(s):"]
            for r in rows:
                gt = " GPU" if r.get("gpu") else ""
                lines.append(
                    f"  {r['task_id']}  {r['status']:<7s} rc={r['rc']}{gt}  {r['elapsed_s']:5.1f}s  "
                    f"{r['log_link']}  {r['cmd'][:54]}"
                )
            return "\n".join(lines)
        if act == "drain":
            done = mgr.drain_completed()
            if not done:
                return "[task] (no new completions)"
            return "\n".join(
                f"[task_done] {r['task_id']} {r['status']} rc={r['rc']} ({r['elapsed_s']}s) {r['log_link']}"
                for r in done
            )
        if act in ("status", "get") and len(parts) >= 2:
            r = mgr.status(parts[1])
            if not r.get("ok"):
                return f"error: {r.get('error')}"
            tail = (r.get("tail") or "").strip()
            return (
                f"[task] {r['task_id']} status={r['status']} rc={r['rc']} "
                f"elapsed={r['elapsed_s']}s log={r['log_link']}"
                + (f"\n{tail}" if tail else "")
            )
        if act in ("kill", "stop", "cancel") and len(parts) >= 2:
            r = mgr.kill(parts[1])
            return f"[task] killed {r['task_id']} status={r.get('status')}" if r.get("ok") else f"error: {r.get('error')}"
        if act == "send" and len(parts) >= 3:
            r = mgr.send_input(parts[1], parts[2] + "\n")
            return f"[task] sent {r['sent_bytes']}B to {r['task_id']}" if r.get("ok") else f"error: {r.get('error')}"
        return "error: usage: task [list | drain | status <id> | kill <id> | send <id> <text>]"
    return None


@dataclass
class ApprovalRequest:
    """Represents a pending shell confirmation waiting for user input at the async prompt."""

    request_id: int
    cmd: str
    prompt: str
    created_at: float = field(default_factory=time.monotonic)
    event: threading.Event = field(default_factory=threading.Event)
    response: str = "n"


class ApprovalQueue:
    """Coordinates shell (Y/n/s/a) prompts between worker threads and the async input loop."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        *,
        default_timeout_s: float | None = 120.0,
    ) -> None:
        self.event_bus = event_bus
        self.default_timeout_s = default_timeout_s
        self._lock = threading.Lock()
        self._pending: deque[ApprovalRequest] = deque()
        self._next_id = 0

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending)

    def current_prompt(self) -> ApprovalRequest | None:
        with self._lock:
            return self._pending[0] if self._pending else None

    def request_approval(
        self,
        cmd: str,
        prompt: str,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Enqueue an approval request and wait until resolved, cancelled, or timed out."""
        with self._lock:
            self._next_id += 1
            req = ApprovalRequest(request_id=self._next_id, cmd=cmd, prompt=prompt)
            self._pending.append(req)

        if self.event_bus is not None:
            self.event_bus.emit(
                "approval",
                f"Approve shell (#{req.request_id}): $ {cmd}  [reply y / n / s / a]",
                request_id=req.request_id,
                cmd=cmd,
            )

        wait_limit = self.default_timeout_s if timeout is None else timeout
        deadline = (time.monotonic() + wait_limit) if wait_limit is not None else None

        while not req.event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                self.resolve("n", request_id=req.request_id)
                return "n"
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    with self._lock:
                        if req in self._pending:
                            self._pending.remove(req)
                    if self.event_bus is not None:
                        self.event_bus.emit(
                            "approval",
                            f"Approval #{req.request_id} timed out -> declined",
                            request_id=req.request_id,
                        )
                    return "n"
                req.event.wait(timeout=min(0.2, rem))
            else:
                req.event.wait(timeout=0.2)

        return req.response

    def resolve(self, answer: str, *, request_id: int | None = None) -> bool:
        """Resolve the active (or specified) approval request with user answer."""
        cleaned = (answer or "").strip().lower()
        with self._lock:
            if not self._pending:
                return False
            target: ApprovalRequest | None = None
            if request_id is None:
                target = self._pending.popleft()
            else:
                for item in self._pending:
                    if item.request_id == request_id:
                        target = item
                        self._pending.remove(item)
                        break
            if target is None:
                return False
            target.response = cleaned
            target.event.set()
            return True

    def cancel_all(self) -> int:
        """Decline and unblock all pending approval requests."""
        count = 0
        with self._lock:
            while self._pending:
                req = self._pending.popleft()
                req.response = "n"
                req.event.set()
                count += 1
        return count


@dataclass
class _WorkerJob:
    job_id: int
    label: str
    fn: Callable[[threading.Event], Any]
    done_event: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None
    started_at: float = 0.0
    stage: str = ""


class TaskWorker:
    """Serialized single-slot background worker keeping the REPL input loop non-blocking."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        approval_queue: ApprovalQueue | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.approval_queue = approval_queue
        self._queue: queue.Queue[_WorkerJob | None] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._cancel_event = threading.Event()
        self._current_job: _WorkerJob | None = None
        self._next_job_id = 0

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._current_job is not None or not self._queue.empty()

    @property
    def current_label(self) -> str:
        with self._lock:
            return self._current_job.label if self._current_job is not None else ""

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def set_stage(self, stage: str) -> None:
        """Update sub-stage label of the currently running job (e.g. 'concept', 'mesh+paint')."""
        with self._lock:
            if self._current_job is not None:
                self._current_job.stage = str(stage or "").strip()

    def status_snapshot(self) -> tuple[str, str, float, int]:
        """Return `(label, stage, elapsed_s, queued_count)` for UI dock/status indicators."""
        with self._lock:
            job = self._current_job
            queued = self._queue.qsize()
            if job is None:
                return "", "", 0.0, queued
            elapsed = max(0.0, time.monotonic() - job.started_at) if job.started_at > 0.0 else 0.0
            return job.label, job.stage, elapsed, queued

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_flag.clear()
            self._thread = threading.Thread(target=self._run_loop, name="gin-worker", daemon=True)
            self._thread.start()

    def submit(
        self,
        label: str,
        fn: Callable[[threading.Event], Any],
    ) -> int:
        """Enqueue a job for background execution and return its job_id."""
        self.start()
        with self._lock:
            self._next_job_id += 1
            job = _WorkerJob(job_id=self._next_job_id, label=label, fn=fn)
            was_busy = self._current_job is not None
        self._queue.put(job)
        if was_busy and self.event_bus is not None:
            self.event_bus.emit("worker", f"Queued #{job.job_id}: {label}", job_id=job.job_id)
        return job.job_id

    def cancel_current(self) -> bool:
        """Signal active job to cancel cleanly and unblock any pending approval."""
        with self._lock:
            active = self._current_job is not None
        self._cancel_event.set()
        if self.approval_queue is not None:
            self.approval_queue.cancel_all()
        if active and self.event_bus is not None:
            self.event_bus.emit("worker", "Cancellation requested for active task")
        return active

    def wait_idle(self, timeout: float | None = None) -> bool:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while self.is_busy:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_flag.set()
        self.cancel_current()
        # Drain queued unstarted jobs so shutdown does not stall.
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item.done_event.set()
                self._queue.task_done()
        self._queue.put(None)
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_flag.is_set():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                self._queue.task_done()
                break

            with self._lock:
                job.started_at = time.monotonic()
                self._current_job = job
                self._cancel_event.clear()

            if self.event_bus is not None:
                self.event_bus.emit("worker", f"Running: {job.label}", job_id=job.job_id)
            try:
                job.fn(self._cancel_event)
            except KeyboardInterrupt:
                if self.event_bus is not None:
                    self.event_bus.emit("worker", f"Cancelled: {job.label}", job_id=job.job_id)
            except Exception as exc:
                job.error = exc
                if self.event_bus is not None:
                    self.event_bus.emit(
                        "error",
                        f"Task failed ({job.label}): {exc}",
                        job_id=job.job_id,
                        traceback=traceback.format_exc(),
                    )
            finally:
                with self._lock:
                    self._current_job = None
                job.done_event.set()
                self._queue.task_done()
                if self.event_bus is not None:
                    self.event_bus.emit("worker", f"Finished: {job.label}", job_id=job.job_id)
