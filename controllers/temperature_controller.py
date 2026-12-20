"""FastAPI router for equilibrium temperature prediction endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/predict", tags=["Temperature Regression"])


class TemperatureRequest(BaseModel):
    pl_orbsmax: float = Field(..., gt=0)
    st_teff: float = Field(..., gt=0)
    st_rad: float = Field(..., gt=0)


class TemperatureResponse(BaseModel):
    predicted_temperature_kelvin: float
    unit: str
    algorithm: str


@router.post("/temperature", response_model=TemperatureResponse)
def predict_temperature(
    payload: TemperatureRequest, request: Request
) -> TemperatureResponse:
    service = getattr(request.app.state, "temperature_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(
            status_code=503, detail="Temperature regression model is not loaded."
        )
    try:
        return TemperatureResponse(**service.predict(payload.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Temperature inference error: {exc}"
        ) from exc