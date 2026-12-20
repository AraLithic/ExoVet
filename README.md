# ExoVet — NASA Exoplanet Machine Learning & Prediction Platform

ExoVet is a full-stack machine learning web application built with **Python 3.12**, **FastAPI**, **XGBoost**, **Scikit-learn**, vanilla HTML/CSS/JS, and **Docker** using two historical NASA Exoplanet Archive datasets.

> **Experimental ML Disclaimer:** Predictions produced by ExoVet are experimental machine learning outputs and do **not** constitute official NASA determinations or verified astronomical dispositions.

## 1. Project Objectives & Functionalities

- **Functionality A — Exoplanet Classification (`koi_cumulative.csv`):** Binary supervised classification (`CONFIRMED` vs `FALSE POSITIVE`, excluding `CANDIDATE`) using `XGBClassifier` with stratified splitting and preprocessing inside a serialized scikit-learn `Pipeline`.
- **Functionality B — Equilibrium Temperature Prediction (`ps_composite.csv`):** Regression of planetary equilibrium temperature (`pl_eqt`, in Kelvin), comparing a `LinearRegression` baseline against nonlinear `RandomForestRegressor` and `XGBRegressor` models.

## 2. NASA Datasets & Leakage Audit

- **KOI Cumulative Table (`datasets/koi_cumulative.csv`):** 9,564 rows × 49 columns (`#` comment headers skipped). Supervised binary subset filters out `CANDIDATE` records. Input features: `koi_period`, `koi_impact`, `koi_duration`, `koi_depth`, `koi_model_snr`, `koi_steff`, `koi_slogg`, `koi_srad`, `koi_prad`, `koi_teq`. Vetting/disposition leakage columns (`koi_score`, `koi_pdisposition`, `koi_fpflag_*`) are excluded.
- **Planetary Systems Composite Parameters (`datasets/ps_composite.csv`):** 6,107 rows × 84 columns. Input features: `pl_orbsmax`, `st_teff`, `st_rad`; target: `pl_eqt`. Missing `pl_eqt` rows are dropped rather than imputed; input features use median imputation inside the fitted `Pipeline`.

## 3. Model Training & Evaluation Metrics

Train standalone artifacts (independent of API startup):

```bash
python -m services.model_training