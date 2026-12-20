"""Inference service for exoplanet equilibrium temperature regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from services.preprocessing import TEMPERATURE_FEATURES


class TemperatureService:
    """Loads the serialized temperature regressor pipeline and serves predictions."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Regressor artifact missing: {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file missing: {self.metadata_path}")

        self.pipeline = joblib.load(self.model_path)
        full_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.metadata = full_meta.get("temperature_regression", {})

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, payload: dict[str, float | None]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Temperature regression model is not loaded.")

        ordered_features = self.metadata.get("features") or TEMPERATURE_FEATURES
        row = {col: payload.get(col) for col in ordered_features}
        frame = pd.DataFrame([row], columns=ordered_features)

        pred_kelvin = float(self.pipeline.predict(frame)[0])
        return {
            "predicted_temperature_kelvin": round(pred_kelvin, 2),
            "unit": "Kelvin",
            "algorithm": self.metadata.get("algorithm", "Unknown"),
        }