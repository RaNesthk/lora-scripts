from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import secrets
import threading
from typing import List, Optional

from mikazuki.catalog import CatalogService, get_catalog_service
from mikazuki.compiler.models import TrainDraft
from mikazuki.storage.paths import profiles_dir

from .models import (
    PROFILE_VERSION,
    TrainingProfile,
    TrainingProfileCreate,
    TrainingProfileSummary,
    TrainingProfileUpdate,
)

logger = logging.getLogger(__name__)

PROFILE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_SLUG_INVALID_PATTERN = re.compile(r"[^a-z0-9]+")


class ProfileValidationError(ValueError):
    """Raised when a profile id or payload violates service constraints."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_profile_id(profile_id: str) -> str:
    if not isinstance(profile_id, str) or not PROFILE_ID_PATTERN.match(profile_id):
        raise ProfileValidationError("invalid profile id")
    return profile_id


def _build_profile_id(name: str, root: Path) -> str:
    slug = _SLUG_INVALID_PATTERN.sub("-", name.lower()).strip("-")[:48]
    prefix = slug or "profile"
    for _ in range(16):
        candidate = f"{prefix}-{secrets.token_hex(4)}"
        if not (root / f"{candidate}.json").exists():
            return candidate
    return f"profile-{secrets.token_hex(8)}"


def _sanitize_draft(draft: TrainDraft, catalog: CatalogService) -> TrainDraft:
    trainer = catalog.get_trainer(draft.trainerId)
    if trainer is None:
        raise ProfileValidationError(f"unknown trainerId: {draft.trainerId}")

    sensitive_names = {
        param_name
        for param_name, definition in trainer.params.items()
        if definition.sensitive
    }
    if not sensitive_names:
        return draft.model_copy(deep=True)

    dumped = draft.model_dump()
    dumped["modelAssets"] = {
        key: value
        for key, value in dumped.get("modelAssets", {}).items()
        if key not in sensitive_names
    }
    dumped["params"] = {
        key: value
        for key, value in dumped.get("params", {}).items()
        if key not in sensitive_names
    }
    return TrainDraft.model_validate(dumped)


class ProfileStore:
    def __init__(
        self,
        root: Optional[Path] = None,
        catalog: Optional[CatalogService] = None,
    ) -> None:
        self.root = (root if root is not None else profiles_dir()).resolve()
        self._catalog = catalog
        self._lock = threading.RLock()

    def _catalog_service(self) -> CatalogService:
        return self._catalog if self._catalog is not None else get_catalog_service()

    def _profile_path(self, profile_id: str) -> Path:
        validated = _validate_profile_id(profile_id)
        candidate = (self.root / f"{validated}.json").resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ProfileValidationError("profile path escapes storage root") from exc
        return candidate

    def _read_profile_file(self, path: Path) -> Optional[TrainingProfile]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return TrainingProfile.model_validate(raw)
        except FileNotFoundError:
            return None
        except Exception as exc:
            logger.warning("Skipping unreadable training profile %s: %s", path.name, exc)
            return None

    def _write_profile_file(self, path: Path, profile: TrainingProfile) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        payload = json.dumps(profile.model_dump(), ensure_ascii=False, indent=2) + "\n"
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def list_profiles(self, trainer_id: Optional[str] = None) -> List[TrainingProfileSummary]:
        with self._lock:
            if not self.root.exists():
                return []
            items: List[TrainingProfileSummary] = []
            for path in sorted(self.root.glob("*.json")):
                profile = self._read_profile_file(path)
                if profile is None:
                    continue
                if trainer_id and profile.trainerId != trainer_id:
                    continue
                items.append(
                    TrainingProfileSummary(
                        id=profile.id,
                        name=profile.name,
                        description=profile.description,
                        trainerId=profile.trainerId,
                        outputName=profile.outputName,
                        manifestHash=profile.manifestHash,
                        createdAt=profile.createdAt,
                        updatedAt=profile.updatedAt,
                    )
                )
            items.sort(key=lambda item: (item.updatedAt, item.id), reverse=True)
            return items

    def get_profile(self, profile_id: str) -> Optional[TrainingProfile]:
        path = self._profile_path(profile_id)
        with self._lock:
            if not path.exists():
                return None
            return self._read_profile_file(path)

    def create_profile(self, payload: TrainingProfileCreate) -> TrainingProfile:
        catalog = self._catalog_service()
        sanitized_draft = _sanitize_draft(payload.draft, catalog)
        now = _utc_now_iso()
        with self._lock:
            profile_id = _build_profile_id(payload.name, self.root)
            path = self._profile_path(profile_id)
            profile = TrainingProfile(
                version=PROFILE_VERSION,
                id=profile_id,
                name=payload.name,
                description=payload.description,
                trainerId=sanitized_draft.trainerId,
                outputName=(sanitized_draft.name or "").strip(),
                manifestHash=payload.manifestHash or catalog.manifest_hash,
                createdAt=now,
                updatedAt=now,
                draft=sanitized_draft,
            )
            self._write_profile_file(path, profile)
            return profile

    def update_profile(
        self,
        profile_id: str,
        payload: TrainingProfileUpdate,
    ) -> Optional[TrainingProfile]:
        path = self._profile_path(profile_id)
        catalog = self._catalog_service()
        with self._lock:
            existing = self._read_profile_file(path)
            if existing is None:
                return None

            next_draft = (
                _sanitize_draft(payload.draft, catalog)
                if payload.draft is not None
                else existing.draft
            )
            next_name = payload.name if payload.name is not None else existing.name
            next_description = (
                payload.description if payload.description is not None else existing.description
            )
            next_manifest = (
                payload.manifestHash
                if payload.manifestHash is not None
                else (catalog.manifest_hash if payload.draft is not None else existing.manifestHash)
            )
            updated = TrainingProfile(
                version=PROFILE_VERSION,
                id=existing.id,
                name=next_name,
                description=next_description,
                trainerId=next_draft.trainerId,
                outputName=(next_draft.name or "").strip(),
                manifestHash=next_manifest,
                createdAt=existing.createdAt,
                updatedAt=_utc_now_iso(),
                draft=next_draft,
            )
            self._write_profile_file(path, updated)
            return updated

    def delete_profile(self, profile_id: str) -> bool:
        path = self._profile_path(profile_id)
        with self._lock:
            if not path.exists():
                return False
            path.unlink()
            return True


_store_lock = threading.Lock()
_store_instance: Optional[ProfileStore] = None


def get_profile_store() -> ProfileStore:
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = ProfileStore()
    return _store_instance
