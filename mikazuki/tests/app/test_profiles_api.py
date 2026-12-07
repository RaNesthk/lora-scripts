import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from mikazuki.app import profiles_api
from mikazuki.profiles.store import ProfileStore


def _sample_draft(trainer_id: str = "sdxl.lora", name: str = "my_lora", **extra_params):
    return {
        "trainerId": trainer_id,
        "name": name,
        "modelAssets": {"pretrained_model_name_or_path": "models/base.safetensors"},
        "dataset": {
            "mode": "simple",
            "root": "train/demo",
            "captionExtension": ".txt",
            "resolution": [1024, 1024],
            "batchSize": 2,
            "numRepeats": 3,
        },
        "params": {
            "learning_rate": 0.0001,
            "network_dim": 32,
            **extra_params,
        },
        "runtime": {
            "gpuIds": ["0"],
            "numCpuThreadsPerProcess": 6,
        },
        "sample": {
            "enabled": True,
            "everyNEpochs": 2,
            "prompts": [{"prompt": "1girl, portrait", "width": 1024, "height": 1024, "seed": 42}],
        },
    }


class ProfilesApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProfileStore(root=Path(self.temporary.name) / "profiles")
        self.app = FastAPI()
        self.app.include_router(profiles_api.router, prefix="/api/v2/profiles")

    async def test_profile_crud_and_trainer_filter(self):
        with patch.object(profiles_api, "get_profile_store", return_value=self.store):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                empty = await client.get("/api/v2/profiles")
                self.assertEqual(empty.status_code, 200)
                self.assertEqual(empty.json(), {"profiles": []})

                created_sdxl = await client.post(
                    "/api/v2/profiles",
                    json={
                        "name": "SDXL Anime Character",
                        "description": "Balanced LR for character LoRA",
                        "draft": _sample_draft("sdxl.lora", "char_v1"),
                    },
                )
                self.assertEqual(created_sdxl.status_code, 201)
                sdxl_body = created_sdxl.json()
                self.assertEqual(sdxl_body["name"], "SDXL Anime Character")
                self.assertEqual(sdxl_body["trainerId"], "sdxl.lora")
                self.assertEqual(sdxl_body["outputName"], "char_v1")
                self.assertEqual(sdxl_body["draft"]["params"]["network_dim"], 32)
                sdxl_id = sdxl_body["id"]

                created_flux = await client.post(
                    "/api/v2/profiles",
                    json={
                        "name": "Flux 风格预设",
                        "draft": _sample_draft("flux.lora", "flux_style"),
                    },
                )
                self.assertEqual(created_flux.status_code, 201)
                flux_id = created_flux.json()["id"]

                listed = await client.get("/api/v2/profiles")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(len(listed.json()["profiles"]), 2)

                filtered = await client.get("/api/v2/profiles", params={"trainer_id": "sdxl.lora"})
                self.assertEqual(filtered.status_code, 200)
                self.assertEqual([item["id"] for item in filtered.json()["profiles"]], [sdxl_id])

                fetched = await client.get(f"/api/v2/profiles/{sdxl_id}")
                self.assertEqual(fetched.status_code, 200)
                self.assertEqual(fetched.json()["draft"]["dataset"]["batchSize"], 2)

                updated = await client.put(
                    f"/api/v2/profiles/{sdxl_id}",
                    json={
                        "name": "SDXL Anime Character v2",
                        "description": "Higher rank",
                        "draft": _sample_draft("sdxl.lora", "char_v2", network_dim=64),
                    },
                )
                self.assertEqual(updated.status_code, 200)
                self.assertEqual(updated.json()["name"], "SDXL Anime Character v2")
                self.assertEqual(updated.json()["outputName"], "char_v2")
                self.assertEqual(updated.json()["draft"]["params"]["network_dim"], 64)
                self.assertEqual(updated.json()["createdAt"], sdxl_body["createdAt"])

                deleted = await client.delete(f"/api/v2/profiles/{flux_id}")
                self.assertEqual(deleted.status_code, 200)
                self.assertEqual(deleted.json(), {"deleted": True, "id": flux_id})

                missing = await client.get(f"/api/v2/profiles/{flux_id}")
                self.assertEqual(missing.status_code, 404)

    async def test_sensitive_params_are_stripped_on_save(self):
        with patch.object(profiles_api, "get_profile_store", return_value=self.store):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                response = await client.post(
                    "/api/v2/profiles",
                    json={
                        "name": "No Secrets",
                        "draft": _sample_draft(
                            "sdxl.lora",
                            "safe_run",
                            wandb_api_key="super-secret-key",
                            huggingface_token="hf_secret",
                        ),
                    },
                )
                self.assertEqual(response.status_code, 201)
                params = response.json()["draft"]["params"]
                self.assertNotIn("wandb_api_key", params)
                self.assertNotIn("huggingface_token", params)
                self.assertEqual(params["network_dim"], 32)

    async def test_validation_errors_and_path_boundaries(self):
        with patch.object(profiles_api, "get_profile_store", return_value=self.store):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                empty_name = await client.post(
                    "/api/v2/profiles",
                    json={"name": "   ", "draft": _sample_draft()},
                )
                self.assertEqual(empty_name.status_code, 422)

                unknown_trainer = await client.post(
                    "/api/v2/profiles",
                    json={"name": "Invalid Trainer", "draft": _sample_draft("nonexistent.lora")},
                )
                self.assertEqual(unknown_trainer.status_code, 400)

                invalid_id = await client.get("/api/v2/profiles/..bad")
                self.assertEqual(invalid_id.status_code, 400)

                not_found_put = await client.put(
                    "/api/v2/profiles/does-not-exist",
                    json={"name": "Updated"},
                )
                self.assertEqual(not_found_put.status_code, 404)

                not_found_delete = await client.delete("/api/v2/profiles/does-not-exist")
                self.assertEqual(not_found_delete.status_code, 404)

    async def test_corrupt_profile_file_is_skipped_in_listing(self):
        self.store.root.mkdir(parents=True, exist_ok=True)
        (self.store.root / "corrupt.json").write_text("{not valid json", encoding="utf-8")
        with patch.object(profiles_api, "get_profile_store", return_value=self.store):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                created = await client.post(
                    "/api/v2/profiles",
                    json={"name": "Valid Profile", "draft": _sample_draft()},
                )
                self.assertEqual(created.status_code, 201)
                listed = await client.get("/api/v2/profiles")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(len(listed.json()["profiles"]), 1)
                self.assertEqual(listed.json()["profiles"][0]["name"], "Valid Profile")

    async def test_write_oserror_returns_503(self):
        with patch.object(profiles_api, "get_profile_store", return_value=self.store):
            with patch.object(self.store, "_write_profile_file", side_effect=PermissionError("read-only")):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=self.app),
                    base_url="http://test",
                ) as client:
                    response = await client.post(
                        "/api/v2/profiles",
                        json={"name": "Readonly Test", "draft": _sample_draft()},
                    )
                    self.assertEqual(response.status_code, 503)
                    self.assertIn("read-only", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
