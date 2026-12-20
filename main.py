"""Application entry point for the ExoVet FastAPI backend."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from controllers.classification_controller import router as classification_router
from controllers.temperature_controller import router as temperature_router
from services.classification_service import ClassificationService
from services.temperature_service import TemperatureService

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifact"
TEMPLATES_DIR = BASE_DIR / "templates"


@asynccontextmanager
async def lifespan(app: FastAPI):
    cls_svc = ClassificationService(
        ARTIFACT_DIR / "exoplanet_classifier.pkl",
        ARTIFACT_DIR / "model_metadata.json",
    )
    reg_svc = TemperatureService(
        ARTIFACT_DIR / "temperature_regressor.pkl",
        ARTIFACT_DIR / "model_metadata.json",
    )
    errors: list[str] = []
    for label, svc in (("classification", cls_svc), ("temperature", reg_svc)):
        try:
            svc.load()
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    app.state.classification_service = cls_svc
    app.state.temperature_service = reg_svc
    app.state.load_errors = errors

    meta_path = ARTIFACT_DIR / "model_metadata.json"
    app.state.metadata = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    yield


app = FastAPI(
    title="ExoVet API",
    description="NASA Exoplanet Machine Learning & Prediction Platform",
    version="1.0.0",
    lifespan=lifespan,
)

if TEMPLATES_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(TEMPLATES_DIR)), name="static")

app.include_router(classification_router)
app.include_router(temperature_router)


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    idx = TEMPLATES_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(idx)


@app.get("/health")
def health() -> dict[str, Any]:
    cls_ok = bool(
        getattr(app.state, "classification_service", None)
        and app.state.classification_service.is_loaded
    )
    reg_ok = bool(
        getattr(app.state, "temperature_service", None)
        and app.state.temperature_service.is_loaded
    )
    return {
        "status": "ok" if (cls_ok and reg_ok) else "degraded",
        "classifier_loaded": cls_ok,
        "temperature_regressor_loaded": reg_ok,
        "errors": getattr(app.state, "load_errors", []),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    meta = getattr(app.state, "metadata", {})
    if not meta:
        raise HTTPException(status_code=404, detail="Model metadata not available.")
    return meta