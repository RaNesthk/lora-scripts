from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status

from mikazuki.profiles import (
    ProfileValidationError,
    TrainingProfileCreate,
    TrainingProfileUpdate,
    get_profile_store,
)

router = APIRouter()


@router.get("")
async def list_profiles(trainer_id: Optional[str] = Query(default=None)):
    items = get_profile_store().list_profiles(trainer_id=trainer_id)
    return {"profiles": [item.model_dump() for item in items]}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_profile(payload: TrainingProfileCreate):
    try:
        profile = get_profile_store().create_profile(payload)
    except ProfileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"failed to save training profile: {exc}") from exc
    return profile.model_dump()


@router.get("/{profile_id}")
async def get_profile(profile_id: str):
    try:
        profile = get_profile_store().get_profile(profile_id)
    except ProfileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if profile is None:
        raise HTTPException(status_code=404, detail="profile not found")
    return profile.model_dump()


@router.put("/{profile_id}")
async def update_profile(profile_id: str, payload: TrainingProfileUpdate):
    try:
        profile = get_profile_store().update_profile(profile_id, payload)
    except ProfileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"failed to update training profile: {exc}") from exc
    if profile is None:
        raise HTTPException(status_code=404, detail="profile not found")
    return profile.model_dump()


@router.delete("/{profile_id}")
async def delete_profile(profile_id: str):
    try:
        deleted = get_profile_store().delete_profile(profile_id)
    except ProfileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"failed to delete training profile: {exc}") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="profile not found")
    return {"deleted": True, "id": profile_id}
