"""DengueWatch standalone model inference."""

from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def load_artifacts(artifact_dir=ARTIFACT_DIR):
    """Load the frozen model and preprocessing parameters."""
    artifact_dir = Path(artifact_dir)

    with open(artifact_dir / "model_metadata.json",
              "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with np.load(artifact_dir / "preprocessing.npz") as data:
        mean = data["mean"].copy()
        std = data["std"].copy()

    with open(artifact_dir / "tuned_random_forest.pkl", "rb") as f:
        model = pickle.load(f)

    return model, mean, std, metadata


def predict(df, artifact_dir=ARTIFACT_DIR):
    """
    Return next-week hotspot probabilities.

    Input:
        pandas DataFrame containing all required raw features.

    Output:
        One-dimensional NumPy array of probabilities.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    model, mean, std, metadata = load_artifacts(artifact_dir)

    features = metadata["feature_names"]

    missing = [col for col in features if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[features].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Input features contain missing or infinite values"
        )

    if len(features) != len(mean) or len(mean) != len(std):
        raise ValueError("Preprocessing dimensions do not match")

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid preprocessing parameters")

    if np.any(std <= 0):
        raise ValueError("Standard deviations must be positive")

    X_scaled = (X - mean) / std

    probabilities = np.asarray(
        model.predict_proba(X_scaled)
    ).reshape(-1)

    if len(probabilities) != len(df):
        raise ValueError("Prediction count does not match input rows")

    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probabilities")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Model returned probabilities outside [0, 1]")

    return probabilities


def rank_weekly_alerts(df, budget=5):
    """
    Select up to budget highest-risk eligible areas per target week.

    Required columns:
        planning_area, target_week, new_eligible,
        predicted_probability
    """
    required = [
        "planning_area",
        "target_week",
        "new_eligible",
        "predicted_probability"
    ]

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if (
        not isinstance(budget, (int, np.integer))
        or isinstance(budget, (bool, np.bool_))
        or budget < 1
    ):
        raise ValueError("budget must be a positive integer")

    if df[required].isna().any().any():
        raise ValueError("Required columns contain missing values")

    if not df["new_eligible"].isin([True, False]).all():
        raise ValueError("new_eligible must contain Boolean values")

    if df.duplicated(["planning_area", "target_week"]).any():
        raise ValueError("Duplicate planning area and target week")

    result = df.loc[df["new_eligible"]].copy()

    result["predicted_probability"] = pd.to_numeric(
        result["predicted_probability"],
        errors="raise"
    )

    if not np.isfinite(result["predicted_probability"]).all():
        raise ValueError("Invalid predicted probabilities")

    if not result["predicted_probability"].between(0, 1).all():
        raise ValueError("Probabilities must be between 0 and 1")

    result = result.sort_values(
        ["target_week", "predicted_probability", "planning_area"],
        ascending=[True, False, True],
        kind="mergesort"
    )

    result = result.groupby(
        "target_week", sort=False
    ).head(budget).copy()

    result["alert_rank"] = (
        result.groupby("target_week").cumcount() + 1
    )

    return result.reset_index(drop=True)
