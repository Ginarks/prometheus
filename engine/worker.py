"""Non-blocking background TaskWorker and thread-safe shell ApprovalQueue."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import queue
import threading
import time
import traceback
from typing import Any

from engine.events import EventBus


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
