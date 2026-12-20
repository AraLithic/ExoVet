"""Inference service for KOI exoplanet classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from services.preprocessing import CLASSIFICATION_FEATURES


class ClassificationService:
    """Loads the serialized XGBoost classifier pipeline and serves predictions."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Classifier artifact missing: {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file missing: {self.metadata_path}")

        self.pipeline = joblib.load(self.model_path)
        full_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.metadata = full_meta.get("classification", {})

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, payload: dict[str, float | None]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Classification model is not loaded.")

        ordered_features = self.metadata.get("features") or CLASSIFICATION_FEATURES
        row = {col: payload.get(col) for col in ordered_features}
        frame = pd.DataFrame([row], columns=ordered_features)

        probs = self.pipeline.predict_proba(frame)[0]
        false_positive_prob = float(probs[0])
        confirmed_prob = float(probs[1])
        predicted_class = "CONFIRMED" if confirmed_prob >= false_positive_prob else "FALSE POSITIVE"

        return {
            "predicted_class": predicted_class,
            "confirmed_probability": round(confirmed_prob, 6),
            "false_positive_probability": round(false_positive_prob, 6),
        }