from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mikazuki.compiler.models import TrainDraft

PROFILE_VERSION = 1


def _clean_name(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("profile name cannot be empty")
    if len(cleaned) > 100:
        raise ValueError("profile name must be at most 100 characters")
    return cleaned


def _clean_description(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) > 500:
        raise ValueError("profile description must be at most 500 characters")
    return cleaned


class TrainingProfileCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    draft: TrainDraft
    manifestHash: Optional[str] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _clean_name(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        return _clean_description(value)


class TrainingProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    description: Optional[str] = None
    draft: Optional[TrainDraft] = None
    manifestHash: Optional[str] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _clean_name(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _clean_description(value)


class TrainingProfileSummary(BaseModel):
    id: str
    name: str
    description: str = ""
    trainerId: str
    outputName: str = ""
    manifestHash: Optional[str] = None
    createdAt: str
    updatedAt: str


class TrainingProfile(TrainingProfileSummary):
    version: int = Field(default=PROFILE_VERSION)
    draft: TrainDraft
