"""FastAPI router for exoplanet classification endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/predict", tags=["Classification"])


class ClassificationRequest(BaseModel):
    koi_period: float = Field(..., gt=0)
    koi_impact: float | None = Field(default=None, ge=0)
    koi_duration: float = Field(..., gt=0)
    koi_depth: float | None = Field(default=None, ge=0)
    koi_model_snr: float | None = Field(default=None, ge=0)
    koi_steff: float | None = Field(default=None, gt=0)
    koi_slogg: float | None = Field(default=None)
    koi_srad: float | None = Field(default=None, gt=0)
    koi_prad: float | None = Field(default=None, gt=0)
    koi_teq: float | None = Field(default=None, gt=0)


class ClassificationResponse(BaseModel):
    predicted_class: str
    confirmed_probability: float
    false_positive_probability: float


@router.post("/classification", response_model=ClassificationResponse)
def predict_classification(
    payload: ClassificationRequest, request: Request
) -> ClassificationResponse:
    service = getattr(request.app.state, "classification_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(status_code=503, detail="Classification model is not loaded.")
    try:
        return ClassificationResponse(**service.predict(payload.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Classification inference error: {exc}"
        ) from exc