"""Dataset loading, leakage-safe validation, and preprocessing pipelines for ExoVet."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFICATION_FEATURES: list[str] = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_prad",
    "koi_teq",
]

CLASSIFICATION_TARGET = "koi_disposition"
CLASSIFICATION_CLASSES = ("FALSE POSITIVE", "CONFIRMED")

TEMPERATURE_FEATURES: list[str] = [
    "pl_orbsmax",
    "st_teff",
    "st_rad",
]

TEMPERATURE_TARGET = "pl_eqt"


def load_nasa_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a NASA Exoplanet Archive CSV while ignoring '#' comment headers."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path, comment="#", low_memory=False)


def prepare_classification_data(
    df: pd.DataFrame,
    drop_feature_na: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Filter KOI to binary CONFIRMED vs FALSE POSITIVE and return (X, y)."""
    required = set(CLASSIFICATION_FEATURES + [CLASSIFICATION_TARGET])
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required KOI columns: {missing_cols}")

    filtered = df[df[CLASSIFICATION_TARGET].isin(CLASSIFICATION_CLASSES)].copy()
    if drop_feature_na:
        filtered = filtered.dropna(subset=CLASSIFICATION_FEATURES)

    X = filtered[CLASSIFICATION_FEATURES].apply(pd.to_numeric, errors="coerce")
    if drop_feature_na:
        mask = X.notna().all(axis=1)
        X = X.loc[mask]
        filtered = filtered.loc[mask]

    y = (filtered[CLASSIFICATION_TARGET] == "CONFIRMED").astype(int).to_numpy()
    return X.reset_index(drop=True), y


def prepare_temperature_data(
    df: pd.DataFrame,
    drop_feature_na: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Filter PS Composite to rows with observed pl_eqt (never impute target)."""
    required = set(TEMPERATURE_FEATURES + [TEMPERATURE_TARGET])
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required PS columns: {missing_cols}")

    work = df[TEMPERATURE_FEATURES + [TEMPERATURE_TARGET]].copy()
    for col in TEMPERATURE_FEATURES + [TEMPERATURE_TARGET]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=[TEMPERATURE_TARGET])
    if drop_feature_na:
        work = work.dropna(subset=TEMPERATURE_FEATURES)

    X = work[TEMPERATURE_FEATURES].reset_index(drop=True)
    y = work[TEMPERATURE_TARGET].to_numpy(dtype=float)
    return X, y


def build_classifier_preprocessor() -> Pipeline:
    """Preprocessing pipeline for XGBoost classification (median impute + scale)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_regressor_preprocessor() -> Pipeline:
    """Preprocessing pipeline for temperature regression (median impute + scale)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )