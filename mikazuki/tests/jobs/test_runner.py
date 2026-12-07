import asyncio
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import Mock, patch

from mikazuki.catalog.models import TrainerDefinition
from mikazuki.compiler.compiler import _build_command
from mikazuki.compiler.models import CompileArtifacts, CompileResult, TrainDraft
from mikazuki.jobs.models import JobRecord
from mikazuki.jobs.resources import DeviceLease
from mikazuki.jobs.runner import (
    JobRunner,
    QueueJobNotFoundError,
    QueueReorderConflictError,
    QueueReorderError,
)


class MemoryJobStore:
    def __init__(self) -> None:
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self.queued = threading.Event()

    def create_job(self, job: JobRecord) -> None:
        with self._lock:
            self._jobs[job.id] = job

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def update_job(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            data = job.model_dump()
            data.update(fields)
            updated = JobRecord(**data)
            self._jobs[job_id] = updated
            if fields.get("state") == "queued":
                self.queued.set()
            return updated


def make_job(job_id: str = "job_test", state: str = "queued") -> JobRecord:
    return JobRecord(
        id=job_id,
        runId="run_test",
        trainerId="flux.lora",
        state=state,
        command=["python", "train.py"],
        createdAt="2026-01-01T00:00:00+00:00",
    )


class RunnerCommandAndEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryJobStore()
        self.runner = JobRunner(store=self.store, max_concurrent=1)  # type: ignore[arg-type]
        self.draft = TrainDraft(
            trainerId="flux.lora",
            runtime={
                "gpuIds": [" 0", "1 "],
                "numCpuThreadsPerProcess": 6,
            },
        )

    def test_build_command_includes_runtime_and_windows_multi_gpu_flags(self) -> None:
        trainer = TrainerDefinition(
            id="flux.lora",
            title="FLUX",
            family="flux",
            task="lora",
            script="scripts/dev/flux_train_network.py",
        )
        train_path = Path("output") / "train.toml"

        with (
            patch("mikazuki.compiler.compiler.sys.executable", "C:/Python/python.exe"),
            patch("mikazuki.compiler.compiler.sys.platform", "win32"),
        ):
            command = _build_command(trainer, train_path, self.draft)

        self.assertEqual(command[:7], [
            "C:/Python/python.exe",
            "-m",
            "accelerate.commands.launch",
            "--num_cpu_threads_per_process",
            "6",
            "--quiet",
            "--rdzv_backend",
        ])
        self.assertIn("c10d", command)
        self.assertIn("--multi_gpu", command)
        self.assertEqual(command[command.index("--num_processes") + 1], "2")
        self.assertEqual(command[-3:-1], ["scripts/dev/flux_train_network.py", "--config_file"])
        self.assertTrue(command[-1].endswith("/output/train.toml"))

    def test_build_command_forces_one_process_for_one_selected_gpu(self) -> None:
        trainer = TrainerDefinition(
            id="flux.lora",
            title="FLUX",
            family="flux",
            task="lora",
            script="scripts/dev/flux_train_network.py",
        )
        draft = TrainDraft(
            trainerId="flux.lora",
            runtime={"gpuIds": ["2"], "numCpuThreadsPerProcess": 4},
        )

        command = _build_command(trainer, Path("output") / "train.toml", draft)

        self.assertNotIn("--multi_gpu", command)
        self.assertEqual(command[command.index("--num_processes") + 1], "1")

    def test_build_env_uses_normalized_gpu_ids_and_hides_unrelated_values(self) -> None:
        with (
            patch.dict(os.environ, {"SECRET_TOKEN": "secret"}, clear=True),
            patch("mikazuki.jobs.runner.sys.platform", "win32"),
        ):
            env = self.runner._build_env(self.draft)

        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["USE_LIBUV"], "0")
        self.assertEqual(env["ACCELERATE_DISABLE_RICH"], "1")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")
        self.assertEqual(env["SECRET_TOKEN"], "secret")
        self.assertNotIn("SECRET_TOKEN", self.runner._public_env(env))


class RunnerQueuedTerminationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryJobStore()
        self.runner = JobRunner(store=self.store, max_concurrent=1)  # type: ignore[arg-type]

    def test_terminating_queued_job_never_starts_a_process(self) -> None:
        job = make_job()
        job.queuePosition = 1
        self.store.create_job(job)
        slot = self.runner._slot
        self.assertTrue(slot.acquire(blocking=False))

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "job.log"
            with patch("mikazuki.jobs.runner.subprocess.Popen") as popen:
                worker = threading.Thread(
                    target=self.runner._run_sync,
                    args=(job.id, job.command, {}, log_path),
                    daemon=True,
                )
                worker.start()
                try:
                    self.assertTrue(self.store.queued.wait(timeout=2))
                    terminated = self.runner.terminate_job(job.id)
                    self.assertIsNotNone(terminated)
                    assert terminated is not None
                    self.assertEqual(terminated.state, "terminated")
                    self.assertIsNotNone(terminated.endedAt)
                    self.assertIsNone(terminated.queuePosition)
                finally:
                    slot.release()

                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
                popen.assert_not_called()

        finished = self.store.get_job(job.id)
        self.assertIsNotNone(finished)
        assert finished is not None
        self.assertEqual(finished.state, "terminated")
        self.assertIsNotNone(finished.endedAt)
        self.assertIsNone(finished.startedAt)
        self.assertIsNone(finished.queuePosition)

    def test_already_canceled_job_never_starts_a_process(self) -> None:
        job = make_job(job_id="job_canceled", state="canceled")
        self.store.create_job(job)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("mikazuki.jobs.runner.subprocess.Popen") as popen:
                self.runner._run_sync(job.id, job.command, {}, Path(temp_dir) / "job.log")
                popen.assert_not_called()

        finished = self.store.get_job(job.id)
        self.assertIsNotNone(finished)
        assert finished is not None
        self.assertEqual(finished.state, "canceled")
        self.assertIsNotNone(finished.endedAt)


class RunnerStartChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryJobStore()
        self.runner = JobRunner(store=self.store, max_concurrent=1)  # type: ignore[arg-type]

    def test_start_job_persists_queued_record_and_schedules_worker(self) -> None:
        draft = TrainDraft(trainerId="flux.lora", name="chain_test")
        compiled = CompileResult(
            runId="run_chain",
            trainerId="flux.lora",
            manifestHash="catalog-hash",
            artifacts=CompileArtifacts(trainConfig="config/runs/run_chain/train.toml"),
            command=["python", "scripts/dev/flux_train_network.py", "--config_file", "train.toml"],
        )

        async def exercise():
            with (
                patch("mikazuki.jobs.runner.compile_draft", return_value=compiled),
                patch.object(self.runner, "_run_sync") as run_sync,
            ):
                result = await self.runner.start_job(draft)
                pending = tuple(self.runner._tasks)
                if pending:
                    await asyncio.gather(*pending)
                return result, run_sync

        result, run_sync = asyncio.run(exercise())

        self.assertIsNotNone(result.job)
        assert result.job is not None
        self.assertEqual(result.job.state, "queued")
        self.assertIsNotNone(self.store.get_job(result.job.id))
        run_sync.assert_called_once()
        self.assertEqual(run_sync.call_args.args[:2], (result.job.id, compiled.command))

    def test_worker_launches_process_and_records_success(self) -> None:
        job = make_job(job_id="job_success")
        self.store.create_job(job)

        class FakeProcess:
            pid = 12345

            def wait(self) -> int:
                return 0

        def launch(*args, **kwargs):
            kwargs["stdout"].write("training started\ntraining finished\n")
            return FakeProcess()

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "job.log"
            with patch("mikazuki.jobs.runner.subprocess.Popen", side_effect=launch) as popen:
                self.runner._run_sync(job.id, job.command, {}, log_path)

            popen.assert_called_once()
            self.assertIn("training started", log_path.read_text(encoding="utf-8"))

        finished = self.store.get_job(job.id)
        self.assertIsNotNone(finished)
        assert finished is not None
        self.assertEqual(finished.state, "succeeded")
        self.assertEqual(finished.exitCode, 0)
        self.assertIsNotNone(finished.startedAt)
        self.assertIsNotNone(finished.endedAt)

    def test_worker_exception_stops_process_before_releasing_gpu(self) -> None:
        job = make_job(job_id="job_wait_failure")
        self.store.create_job(job)
        process = Mock(pid=12345)
        process.wait.side_effect = [OSError("process wait failed"), -9]
        process.poll.return_value = None

        def stop_process(*args, **kwargs):
            self.assertFalse(self.runner._slot.acquire(blocking=False))

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("mikazuki.jobs.runner.subprocess.Popen", return_value=process),
                patch("mikazuki.jobs.runner.kill_proc_tree", side_effect=stop_process) as kill,
            ):
                self.runner._run_sync(job.id, job.command, {}, Path(temp_dir) / "job.log")

        kill.assert_called_once_with(process.pid, including_parent=True)
        self.assertEqual(process.wait.call_count, 2)
        finished = self.store.get_job(job.id)
        self.assertEqual(finished.state, "failed")
        self.assertIn("process wait failed", finished.errorMessage)
        self.assertNotIn(job.id, self.runner._processes)
        self.assertTrue(self.runner._slot.acquire(blocking=False))
        self.runner._slot.release()


class RunnerQueuePriorityAndImmediateTerminationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = MemoryJobStore()
        self.slot = DeviceLease(1)
        self.runner = JobRunner(store=self.store, max_concurrent=1, slot=self.slot)  # type: ignore[arg-type]

    def _compile_result(self, run_id: str) -> CompileResult:
        return CompileResult(
            runId=run_id,
            trainerId="flux.lora",
            manifestHash="catalog-hash",
            artifacts=CompileArtifacts(trainConfig=f"config/runs/{run_id}/train.toml"),
            command=["python", "scripts/dev/flux_train_network.py", "--config_file", f"{run_id}.toml"],
        )

    def test_queued_job_behind_running_job_terminates_immediately_without_waiting(self) -> None:
        first_started = threading.Event()
        release_first = threading.Event()
        executed_configs: list[str] = []

        class ControlledProcess:
            def __init__(self, config_name: str) -> None:
                self.pid = 1000 + len(executed_configs)
                self.config_name = config_name

            def poll(self):
                return None

            def wait(self) -> int:
                if self.config_name == "run_a.toml":
                    first_started.set()
                    release_first.wait(timeout=5)
                return 0

        def fake_popen(command, **kwargs):
            config_name = command[-1]
            executed_configs.append(config_name)
            return ControlledProcess(config_name)

        async def scenario():
            with (
                patch("mikazuki.jobs.runner.jobs_log_dir", return_value=Path(self.temp_dir.name)),
                patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                patch(
                    "mikazuki.jobs.runner.compile_draft",
                    side_effect=[
                        self._compile_result("run_a"),
                        self._compile_result("run_b"),
                        self._compile_result("run_c"),
                    ],
                ),
                patch("mikazuki.jobs.runner.subprocess.Popen", side_effect=fake_popen),
            ):
                job_a = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="a"))).job
                assert job_a is not None
                await asyncio.to_thread(first_started.wait, 3)

                job_b = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="b"))).job
                job_c = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="c"))).job
                assert job_b is not None and job_c is not None

                self.assertEqual([j.id for j in self.runner.list_queued_jobs()], [job_b.id, job_c.id])
                self.assertEqual(self.store.get_job(job_b.id).queuePosition, 1)
                self.assertEqual(self.store.get_job(job_c.id).queuePosition, 2)

                # Terminate queued job_b immediately while job_a is still running
                terminated_b = self.runner.terminate_job(job_b.id)
                self.assertIsNotNone(terminated_b)
                assert terminated_b is not None
                self.assertEqual(terminated_b.state, "terminated")
                self.assertIsNotNone(terminated_b.endedAt)
                self.assertIsNone(terminated_b.queuePosition)
                self.assertEqual(self.store.get_job(job_a.id).state, "running")
                self.assertEqual(self.store.get_job(job_c.id).queuePosition, 1)
                self.assertEqual([j.id for j in self.runner.list_queued_jobs()], [job_c.id])

                release_first.set()
                while self.runner._tasks:
                    await asyncio.gather(*tuple(self.runner._tasks))

                return job_a, job_b, job_c

        job_a, job_b, job_c = asyncio.run(scenario())
        self.assertEqual(executed_configs, ["run_a.toml", "run_c.toml"])
        self.assertEqual(self.store.get_job(job_a.id).state, "succeeded")
        self.assertEqual(self.store.get_job(job_b.id).state, "terminated")
        self.assertEqual(self.store.get_job(job_c.id).state, "succeeded")
        self.assertIn(
            "queued job terminated before process start",
            (Path(self.temp_dir.name) / f"{job_b.id}.log").read_text(encoding="utf-8"),
        )

    def test_reorder_multiple_queued_jobs_changes_execution_order(self) -> None:
        first_started = threading.Event()
        release_first = threading.Event()
        executed_configs: list[str] = []

        class ControlledProcess:
            def __init__(self, config_name: str) -> None:
                self.pid = 2000 + len(executed_configs)
                self.config_name = config_name

            def poll(self):
                return None

            def wait(self) -> int:
                if self.config_name == "run_1.toml":
                    first_started.set()
                    release_first.wait(timeout=5)
                return 0

        def fake_popen(command, **kwargs):
            config_name = command[-1]
            executed_configs.append(config_name)
            return ControlledProcess(config_name)

        async def scenario():
            with (
                patch("mikazuki.jobs.runner.jobs_log_dir", return_value=Path(self.temp_dir.name)),
                patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                patch(
                    "mikazuki.jobs.runner.compile_draft",
                    side_effect=[self._compile_result(f"run_{idx}") for idx in range(1, 6)],
                ),
                patch("mikazuki.jobs.runner.subprocess.Popen", side_effect=fake_popen),
            ):
                j1 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="1"))).job
                assert j1 is not None
                await asyncio.to_thread(first_started.wait, 3)

                j2 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="2"))).job
                j3 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="3"))).job
                j4 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="4"))).job
                j5 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="5"))).job
                assert j2 and j3 and j4 and j5

                reordered = self.runner.reorder_queue([j4.id, j2.id, j5.id, j3.id])
                self.assertEqual([item.id for item in reordered], [j4.id, j2.id, j5.id, j3.id])
                self.assertEqual([item.queuePosition for item in reordered], [1, 2, 3, 4])

                release_first.set()
                while self.runner._tasks:
                    await asyncio.gather(*tuple(self.runner._tasks))

        asyncio.run(scenario())
        self.assertEqual(
            executed_configs,
            ["run_1.toml", "run_4.toml", "run_2.toml", "run_5.toml", "run_3.toml"],
        )

    def test_reorder_while_external_slot_holder_blocks_affects_first_job_popped(self) -> None:
        executed_configs: list[str] = []

        class FastProcess:
            pid = 3001

            def poll(self):
                return None

            def wait(self) -> int:
                return 0

        def fake_popen(command, **kwargs):
            executed_configs.append(command[-1])
            return FastProcess()

        async def scenario():
            self.assertTrue(self.slot.acquire(blocking=False))
            try:
                with (
                    patch("mikazuki.jobs.runner.jobs_log_dir", return_value=Path(self.temp_dir.name)),
                    patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                    patch(
                        "mikazuki.jobs.runner.compile_draft",
                        side_effect=[self._compile_result("run_x"), self._compile_result("run_y")],
                    ),
                    patch("mikazuki.jobs.runner.subprocess.Popen", side_effect=fake_popen),
                ):
                    jx = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="x"))).job
                    jy = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="y"))).job
                    assert jx and jy

                    # Let the worker thread start and block on self.slot.acquire()
                    await asyncio.sleep(0.05)
                    self.assertEqual([j.id for j in self.runner.list_queued_jobs()], [jx.id, jy.id])
                    self.runner.reorder_queue([jy.id, jx.id])
                    self.assertEqual([j.id for j in self.runner.list_queued_jobs()], [jy.id, jx.id])

                    self.slot.release()
                    while self.runner._tasks:
                        await asyncio.gather(*tuple(self.runner._tasks))
            except Exception:
                try:
                    self.slot.release()
                except ValueError:
                    pass
                raise

        asyncio.run(scenario())
        self.assertEqual(executed_configs, ["run_y.toml", "run_x.toml"])

    def test_reorder_validation_and_race_safe_partial_reorder(self) -> None:
        first_started = threading.Event()
        release_first = threading.Event()

        class WaitProcess:
            pid = 4001

            def poll(self):
                return None

            def wait(self) -> int:
                first_started.set()
                release_first.wait(timeout=5)
                return 0

        async def scenario():
            with (
                patch("mikazuki.jobs.runner.jobs_log_dir", return_value=Path(self.temp_dir.name)),
                patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                patch(
                    "mikazuki.jobs.runner.compile_draft",
                    side_effect=[self._compile_result(f"run_r{idx}") for idx in range(1, 5)],
                ),
                patch("mikazuki.jobs.runner.subprocess.Popen", return_value=WaitProcess()),
            ):
                j1 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="r1"))).job
                assert j1 is not None
                await asyncio.to_thread(first_started.wait, 3)

                j2 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="r2"))).job
                j3 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="r3"))).job
                j4 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="r4"))).job
                assert j2 and j3 and j4

                with self.assertRaises(QueueReorderError):
                    self.runner.reorder_queue([])
                with self.assertRaises(QueueReorderError):
                    self.runner.reorder_queue([" "])
                with self.assertRaises(QueueReorderError):
                    self.runner.reorder_queue([j2.id, j2.id])
                with self.assertRaises(QueueJobNotFoundError):
                    self.runner.reorder_queue(["job_missing"])
                with self.assertRaises(QueueReorderConflictError):
                    self.runner.reorder_queue([j1.id])

                # Passing a subset + already-started j1 keeps unmentioned queued j3 at the tail
                reordered = self.runner.reorder_queue([j1.id, j4.id, j2.id])
                self.assertEqual([item.id for item in reordered], [j4.id, j2.id, j3.id])
                self.assertEqual([item.queuePosition for item in reordered], [1, 2, 3])

                release_first.set()
                while self.runner._tasks:
                    await asyncio.gather(*tuple(self.runner._tasks))

        asyncio.run(scenario())

    def test_terminating_all_queued_jobs_while_slot_held_drains_cleanly(self) -> None:
        async def scenario():
            self.assertTrue(self.slot.acquire(blocking=False))
            with (
                patch("mikazuki.jobs.runner.jobs_log_dir", return_value=Path(self.temp_dir.name)),
                patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                patch(
                    "mikazuki.jobs.runner.compile_draft",
                    side_effect=[self._compile_result("run_k1"), self._compile_result("run_k2")],
                ),
                patch("mikazuki.jobs.runner.subprocess.Popen") as popen,
            ):
                k1 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="k1"))).job
                k2 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="k2"))).job
                assert k1 and k2

                await asyncio.sleep(0.05)
                self.assertEqual(self.runner.terminate_job(k1.id).state, "terminated")
                self.assertEqual(self.runner.terminate_job(k2.id).state, "terminated")
                self.assertEqual(self.runner.list_queued_jobs(), [])

                self.slot.release()
                while self.runner._tasks:
                    await asyncio.gather(*tuple(self.runner._tasks))

                popen.assert_not_called()

            self.assertEqual(self.runner._active_workers, 0)
            self.assertTrue(self.slot.acquire(blocking=False))
            self.slot.release()

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
