import asyncio
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Dict, List, Optional

from mikazuki.compiler import TrainDraft, compile_draft
from mikazuki.log import log
from mikazuki.storage.paths import app_root, jobs_log_dir
from mikazuki.tasks import kill_proc_tree

from .models import JobRecord, JobStartResult, TERMINAL_STATES
from .resources import DeviceLease, get_gpu_lease
from .runtime import validate_training_runtime
from .store import JobStore, get_job_store


class QueueReorderError(ValueError):
    """Base error raised when reordering the training queue fails."""


class QueueJobNotFoundError(QueueReorderError):
    """Raised when a reorder request references an unknown job id."""


class QueueReorderConflictError(QueueReorderError):
    """Raised when none of the requested jobs are currently queued."""


@dataclass
class _QueuedJob:
    job_id: str
    command: List[str]
    env: Dict[str, str]
    log_path: Path


class JobRunner:
    def __init__(
        self,
        store: Optional[JobStore] = None,
        max_concurrent: int = 1,
        slot: Optional[DeviceLease] = None,
    ) -> None:
        self.store = store or get_job_store()
        self.max_concurrent = max(1, int(max_concurrent))
        self._slot = slot if slot is not None else get_gpu_lease(self.max_concurrent)
        self._processes: Dict[str, subprocess.Popen] = {}
        self._process_lock = threading.RLock()
        self._queue: List[_QueuedJob] = []
        self._active_workers = 0
        self._tasks: set[asyncio.Task] = set()

    async def start_job(self, draft: TrainDraft, *, validate_paths: bool = True) -> JobStartResult:
        compiled = compile_draft(draft, persist=True, validate_paths=validate_paths)
        if compiled.errors or compiled.runId is None:
            return JobStartResult(compile=compiled)

        compiled.errors.extend(validate_training_runtime(draft.trainerId, compiled.trainConfig))
        if compiled.errors:
            return JobStartResult(compile=compiled)

        created_at = _now()
        job_id = f"job_{compiled.runId}"
        log_path = jobs_log_dir() / f"{job_id}.log"
        artifacts = compiled.artifacts.model_dump(exclude_none=True)
        env = self._build_env(draft)

        with self._process_lock:
            queue_position = len(self._queue) + 1
            job = JobRecord(
                id=job_id,
                runId=compiled.runId,
                trainerId=draft.trainerId,
                name=draft.name,
                state="queued",
                queuePosition=queue_position,
                command=compiled.command,
                env=self._public_env(env),
                artifacts=artifacts,
                logPath=_display_path(log_path),
                createdAt=created_at,
            )
            self.store.create_job(job)
            self._queue.append(
                _QueuedJob(
                    job_id=job_id,
                    command=compiled.command,
                    env=env,
                    log_path=log_path,
                )
            )
            should_spawn = self._active_workers < self.max_concurrent
            if should_spawn:
                self._active_workers += 1

        if should_spawn:
            try:
                task = asyncio.create_task(asyncio.to_thread(self._worker_loop))
            except Exception:
                with self._process_lock:
                    self._active_workers = max(0, self._active_workers - 1)
                raise
            self._tasks.add(task)
            task.add_done_callback(self._finish_worker_task)
        return JobStartResult(job=job, compile=compiled)

    def _finish_worker_task(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            log.error("Training queue worker exited unexpectedly: %s", error)

    def _sync_queue_positions_locked(self) -> None:
        for index, item in enumerate(self._queue, start=1):
            current = self.store.get_job(item.job_id)
            if current is not None and current.queuePosition != index:
                self.store.update_job(item.job_id, queuePosition=index)

    def list_queued_jobs(self) -> List[JobRecord]:
        with self._process_lock:
            result: List[JobRecord] = []
            for item in self._queue:
                job = self.store.get_job(item.job_id)
                if job is not None:
                    result.append(job)
            return result

    def reorder_queue(self, job_ids: List[str]) -> List[JobRecord]:
        if not job_ids:
            raise QueueReorderError("jobIds must not be empty")
        for job_id in job_ids:
            if not isinstance(job_id, str) or not job_id.strip():
                raise QueueReorderError("jobIds must contain non-empty string identifiers")
        if len(set(job_ids)) != len(job_ids):
            raise QueueReorderError("jobIds must not contain duplicate identifiers")

        with self._process_lock:
            for job_id in job_ids:
                if self.store.get_job(job_id) is None:
                    raise QueueJobNotFoundError(f"job not found: {job_id}")

            queued_by_id = {item.job_id: item for item in self._queue}
            ordered = [queued_by_id[job_id] for job_id in job_ids if job_id in queued_by_id]
            if not ordered:
                raise QueueReorderConflictError("none of the specified jobs are currently queued")

            seen = {item.job_id for item in ordered}
            remaining = [item for item in self._queue if item.job_id not in seen]
            previous_queue = list(self._queue)
            self._queue = ordered + remaining
            try:
                self._sync_queue_positions_locked()
            except Exception:
                self._queue = previous_queue
                raise
            return self.list_queued_jobs()

    def terminate_job(self, job_id: str) -> Optional[JobRecord]:
        queued_item: Optional[_QueuedJob] = None
        with self._process_lock:
            job = self.store.get_job(job_id)
            if job is None:
                return None
            if job.state in TERMINAL_STATES:
                return job

            process = self._processes.get(job_id)
            queued_index = next(
                (index for index, item in enumerate(self._queue) if item.job_id == job_id),
                None,
            )

            if process is None:
                updated = self.store.update_job(
                    job_id,
                    state="terminated",
                    endedAt=job.endedAt or _now(),
                    queuePosition=None,
                )
                if queued_index is not None:
                    queued_item = self._queue.pop(queued_index)
                    self._sync_queue_positions_locked()
                process_to_kill = None
            else:
                updated = self.store.update_job(job_id, state="terminating", queuePosition=None)
                process_to_kill = process

        if queued_item is not None:
            try:
                queued_item.log_path.parent.mkdir(parents=True, exist_ok=True)
                with queued_item.log_path.open("a", encoding="utf-8", errors="replace") as log_file:
                    log_file.write("[runner] queued job terminated before process start\n")
            except OSError as exc:
                log.warning("Unable to append queued termination note for %s: %s", job_id, exc)
            return updated

        if process_to_kill is not None:
            if process_to_kill.poll() is None:
                try:
                    kill_proc_tree(process_to_kill.pid, including_parent=True)
                except Exception as exc:
                    self.store.update_job(job_id, errorMessage=str(exc))
            return self.store.get_job(job_id)

        return updated

    def _worker_loop(self) -> None:
        decremented = False
        try:
            while True:
                with self._process_lock:
                    if not self._queue:
                        self._active_workers = max(0, self._active_workers - 1)
                        decremented = True
                        return

                self._slot.acquire()
                try:
                    with self._process_lock:
                        if not self._queue:
                            self._active_workers = max(0, self._active_workers - 1)
                            decremented = True
                            return
                        item = self._queue.pop(0)
                        current = self.store.get_job(item.job_id)
                        if current is not None and current.queuePosition is not None:
                            self.store.update_job(item.job_id, queuePosition=None)
                        self._sync_queue_positions_locked()

                    try:
                        self._run_sync(
                            item.job_id,
                            item.command,
                            item.env,
                            item.log_path,
                            slot_acquired=True,
                        )
                    except Exception as exc:
                        with self._process_lock:
                            self._processes.pop(item.job_id, None)
                        current = self.store.get_job(item.job_id)
                        if current is not None and current.state not in TERMINAL_STATES:
                            self.store.update_job(
                                item.job_id,
                                state="failed",
                                endedAt=_now(),
                                queuePosition=None,
                                errorMessage=str(exc),
                            )
                finally:
                    self._slot.release()
        finally:
            if not decremented:
                with self._process_lock:
                    self._active_workers = max(0, self._active_workers - 1)

    def _run_sync(
        self,
        job_id: str,
        command: list,
        env: Dict[str, str],
        log_path: Path,
        *,
        slot_acquired: bool = False,
    ) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        acquired = False
        if not slot_acquired:
            acquired = self._slot.acquire(blocking=False)
            if not acquired:
                with self._process_lock:
                    current = self.store.get_job(job_id)
                    if current is not None and current.state not in TERMINAL_STATES | {"terminating"}:
                        self.store.update_job(job_id, state="queued")
                self._slot.acquire()
            acquired = True

        try:
            with self._process_lock:
                if self._finish_if_not_startable(job_id):
                    return

            with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
                log_file.write(f"$ {' '.join(command)}\n")
                log_file.flush()

                process = None
                try:
                    with self._process_lock:
                        if self._finish_if_not_startable(job_id):
                            log_file.write("[runner] job canceled before process start\n")
                            return
                        process = subprocess.Popen(
                            command,
                            cwd=str(app_root()),
                            env=env,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                        )
                        self._processes[job_id] = process
                        self.store.update_job(
                            job_id,
                            state="running",
                            startedAt=_now(),
                            queuePosition=None,
                        )

                    exit_code = process.wait()
                    with self._process_lock:
                        self._processes.pop(job_id, None)
                        current = self.store.get_job(job_id)
                        if current is not None and current.state == "terminating":
                            final_state = "terminated"
                        else:
                            final_state = "succeeded" if exit_code == 0 else "failed"
                        self.store.update_job(
                            job_id,
                            state=final_state,
                            endedAt=_now(),
                            exitCode=exit_code,
                            queuePosition=None,
                        )
                except Exception as exc:
                    error = str(exc)
                    if process is not None and process.poll() is None:
                        try:
                            kill_proc_tree(process.pid, including_parent=True)
                            process.wait()
                        except Exception as cleanup_error:
                            error = f"{error}; process cleanup failed: {cleanup_error}"
                    with self._process_lock:
                        self._processes.pop(job_id, None)
                        self.store.update_job(
                            job_id,
                            state="failed",
                            endedAt=_now(),
                            queuePosition=None,
                            errorMessage=error,
                        )
                    log_file.write(f"\n[runner] {error}\n")
        finally:
            with self._process_lock:
                self._processes.pop(job_id, None)
            if not slot_acquired and acquired:
                self._slot.release()

    def _finish_if_not_startable(self, job_id: str) -> bool:
        current = self.store.get_job(job_id)
        if current is None:
            return True
        if current.state not in TERMINAL_STATES | {"terminating"}:
            return False

        if current.state == "terminating":
            self.store.update_job(
                job_id,
                state="terminated",
                endedAt=current.endedAt or _now(),
                queuePosition=None,
            )
        elif current.state == "canceled" and (current.endedAt is None or current.queuePosition is not None):
            self.store.update_job(
                job_id,
                state="canceled",
                endedAt=current.endedAt or _now(),
                queuePosition=None,
            )
        elif current.queuePosition is not None:
            self.store.update_job(job_id, queuePosition=None)
        return True

    def _build_env(self, draft: TrainDraft) -> Dict[str, str]:
        env = os.environ.copy()
        env["ACCELERATE_DISABLE_RICH"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONWARNINGS"] = "ignore::FutureWarning,ignore::UserWarning"
        if draft.runtime.gpuIds:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(draft.runtime.gpuIds)
        if sys.platform == "win32" and len(draft.runtime.gpuIds) > 1:
            env["USE_LIBUV"] = "0"
        return env

    def _public_env(self, env: Dict[str, str]) -> Dict[str, str]:
        keys = ["CUDA_VISIBLE_DEVICES", "ACCELERATE_DISABLE_RICH", "PYTHONUNBUFFERED", "USE_LIBUV"]
        return {key: env[key] for key in keys if key in env}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _display_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


@lru_cache(maxsize=1)
def get_job_runner() -> JobRunner:
    return JobRunner()
