import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from mikazuki.app import api_v2
from mikazuki.compiler.models import CompileArtifacts, CompileResult, TrainDraft
from mikazuki.jobs.resources import DeviceLease
from mikazuki.jobs.runner import JobRunner
from mikazuki.jobs.store import JobStore


def _compile_result(run_id: str) -> CompileResult:
    return CompileResult(
        runId=run_id,
        trainerId="flux.lora",
        manifestHash="catalog-hash",
        artifacts=CompileArtifacts(trainConfig=f"config/runs/{run_id}/train.toml"),
        command=["python", "scripts/dev/flux_train_network.py", "--config_file", f"{run_id}.toml"],
    )


class ApiV2JobsQueueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.runs_dir = Path(self.temp_dir.name) / "runs"
        self.logs_dir = Path(self.temp_dir.name) / "logs"
        self.store = JobStore(root=self.runs_dir)
        self.slot = DeviceLease(1)
        self.runner = JobRunner(store=self.store, max_concurrent=1, slot=self.slot)
        self.app = FastAPI()
        self.app.include_router(api_v2.router, prefix="/api/v2")

    async def test_queue_endpoints_reorder_validation_and_immediate_termination(self) -> None:
        first_started = threading.Event()
        release_first = threading.Event()
        executed: list[str] = []

        class ControlledProcess:
            def __init__(self, config_name: str) -> None:
                self.pid = 5000 + len(executed)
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
            executed.append(config_name)
            return ControlledProcess(config_name)

        with (
            patch.object(api_v2, "get_job_store", return_value=self.store),
            patch.object(api_v2, "get_job_runner", return_value=self.runner),
            patch("mikazuki.jobs.runner.jobs_log_dir", return_value=self.logs_dir),
            patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
            patch(
                "mikazuki.jobs.runner.compile_draft",
                side_effect=[_compile_result(name) for name in ("run_a", "run_b", "run_c", "run_d")],
            ),
            patch("mikazuki.jobs.runner.subprocess.Popen", side_effect=fake_popen),
        ):
            job_a = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="a"))).job
            assert job_a is not None
            await asyncio.to_thread(first_started.wait, 3)

            job_b = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="b"))).job
            job_c = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="c"))).job
            job_d = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="d"))).job
            assert job_b and job_c and job_d

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                queue_resp = await client.get("/api/v2/jobs/queue")
                self.assertEqual(queue_resp.status_code, 200)
                self.assertEqual(
                    [item["id"] for item in queue_resp.json()["jobs"]],
                    [job_b.id, job_c.id, job_d.id],
                )
                self.assertEqual(
                    [item["queuePosition"] for item in queue_resp.json()["jobs"]],
                    [1, 2, 3],
                )

                # Validation error cases
                empty_body = await client.put("/api/v2/jobs/queue", json={"jobIds": []})
                self.assertEqual(empty_body.status_code, 422)

                extra_field = await client.put(
                    "/api/v2/jobs/queue",
                    json={"jobIds": [job_b.id], "extra": True},
                )
                self.assertEqual(extra_field.status_code, 422)

                duplicate_ids = await client.put(
                    "/api/v2/jobs/queue",
                    json={"jobIds": [job_b.id, job_b.id]},
                )
                self.assertEqual(duplicate_ids.status_code, 400)

                unknown_id = await client.put(
                    "/api/v2/jobs/queue",
                    json={"jobIds": ["job_missing"]},
                )
                self.assertEqual(unknown_id.status_code, 404)

                running_only = await client.put(
                    "/api/v2/jobs/queue",
                    json={"jobIds": [job_a.id]},
                )
                self.assertEqual(running_only.status_code, 409)

                # Reorder queued jobs
                reordered = await client.put(
                    "/api/v2/jobs/queue",
                    json={"jobIds": [job_d.id, job_b.id, job_c.id]},
                )
                self.assertEqual(reordered.status_code, 200)
                self.assertEqual(
                    [(item["id"], item["queuePosition"]) for item in reordered.json()["jobs"]],
                    [(job_d.id, 1), (job_b.id, 2), (job_c.id, 3)],
                )

                # Terminate queued job_b immediately while job_a is still running
                term_b = await client.post(f"/api/v2/jobs/{job_b.id}/terminate")
                self.assertEqual(term_b.status_code, 200)
                self.assertEqual(term_b.json()["state"], "terminated")
                self.assertNotIn("queuePosition", term_b.json())

                queue_after = await client.get("/api/v2/jobs/queue")
                self.assertEqual(
                    [(item["id"], item["queuePosition"]) for item in queue_after.json()["jobs"]],
                    [(job_d.id, 1), (job_c.id, 2)],
                )

                # Simulate persistence error -> 503
                with patch.object(self.store, "_persist_job", side_effect=OSError("disk full")):
                    os_err = await client.put(
                        "/api/v2/jobs/queue",
                        json={"jobIds": [job_c.id, job_d.id]},
                    )
                    self.assertEqual(os_err.status_code, 503)

            release_first.set()
            while self.runner._tasks:
                await asyncio.gather(*tuple(self.runner._tasks))

        self.assertEqual(executed, ["run_a.toml", "run_d.toml", "run_c.toml"])

    async def test_job_sse_emits_queue_position_updates_and_closes_on_queued_termination(self) -> None:
        self.assertTrue(self.slot.acquire(blocking=False))
        try:
            with (
                patch.object(api_v2, "get_job_store", return_value=self.store),
                patch.object(api_v2, "get_job_runner", return_value=self.runner),
                patch("mikazuki.jobs.runner.jobs_log_dir", return_value=self.logs_dir),
                patch("mikazuki.jobs.runner.validate_training_runtime", return_value=[]),
                patch(
                    "mikazuki.jobs.runner.compile_draft",
                    side_effect=[_compile_result("run_s1"), _compile_result("run_s2")],
                ),
            ):
                job_1 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="s1"))).job
                job_2 = (await self.runner.start_job(TrainDraft(trainerId="flux.lora", name="s2"))).job
                assert job_1 and job_2

                events: list[dict] = []

                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=self.app),
                    base_url="http://test",
                ) as client:
                    async def drive_queue():
                        await asyncio.sleep(0.2)
                        resp = await client.put("/api/v2/jobs/queue", json={"jobIds": [job_2.id, job_1.id]})
                        self.assertEqual(resp.status_code, 200)
                        await asyncio.sleep(1.2)
                        term = await client.post(f"/api/v2/jobs/{job_2.id}/terminate")
                        self.assertEqual(term.status_code, 200)

                    driver = asyncio.create_task(drive_queue())
                    async with client.stream("GET", f"/api/v2/jobs/{job_2.id}/events") as response:
                        self.assertEqual(response.status_code, 200)
                        event_name = ""
                        async for line in response.aiter_lines():
                            if line.startswith("event:"):
                                event_name = line.split(":", 1)[1].strip()
                            elif line.startswith("data:") and event_name == "state":
                                events.append(json.loads(line.split(":", 1)[1].strip()))
                    await driver

                self.assertEqual(
                    [(item["state"], item.get("queuePosition")) for item in events],
                    [("queued", 2), ("queued", 1), ("terminated", None)],
                )

                # Clean up remaining queued job_1 before releasing slot
                self.runner.terminate_job(job_1.id)
        finally:
            self.slot.release()
            while self.runner._tasks:
                await asyncio.gather(*tuple(self.runner._tasks))


if __name__ == "__main__":
    unittest.main()
