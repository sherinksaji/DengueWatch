"""DengueWatch: Member 1 area-week output -> model features -> inference.

Input is the area-week table produced by geo_pipeline.build_area_week, not
individual address records. The function never uses future outcomes as features.
"""

from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd

from data_engineering.geo_pipeline import load_planning_areas, residential_only
from data_engineering.distance_features import (
    build_distance_table,
    add_distance_features,
)

import sys
from modelling import models

sys.modules["models"] = models

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / ".." / "artifacts"
DEFAULT_BOUNDARIES = PROJECT_DIR / ".." / "data" / "raw" / "planning_areas.geojson"

# Frozen feature order from the selected Random Forest notebook.
MODEL_FEATURES = [
    "n_localities",
    "cases_lag1",
    "cases_lag2",
    "cases_lag3",
    "cases_lag4",
    "hot_lag3",
    "hot_lag4",
    "nearest_hot_km",
    "hot_neighbours",
    "week_sin",
    "week_cos",
]


def _read_area_week(data, label):
    if isinstance(data, (str, Path)):
        data = pd.read_csv(data)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame or CSV path")
    required = {"planning_area", "week_start", "n_localities"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{label} missing fields: {sorted(missing)}")
    out = data[["planning_area", "week_start", "n_localities"]].copy()
    if out["planning_area"].isna().any():
        raise ValueError(f"{label} contains missing area names")
    out["planning_area"] = out["planning_area"].astype(str).str.strip().str.upper()
    if (out["planning_area"] == "").any():
        raise ValueError(f"{label} contains blank area names")
    out["week_start"] = pd.to_datetime(out["week_start"], errors="raise").dt.normalize()
    if (
        out["week_start"].isna().any()
        or not (out["week_start"].dt.dayofweek == 0).all()
    ):
        raise ValueError(f"{label} requires valid Monday week_start dates")
    counts = pd.to_numeric(out["n_localities"], errors="raise")
    if (
        counts.isna().any()
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts % 1 != 0).any()
    ):
        raise ValueError(f"{label} needs finite, non-negative integer n_localities")
    out["n_localities"] = counts.astype(float)
    if out.duplicated(["planning_area", "week_start"]).any():
        raise ValueError(f"{label} has duplicate area/week rows")
    if "hotspot" in data.columns:
        expected = (out["n_localities"] >= 3).astype(int).to_numpy()
        supplied = pd.to_numeric(data["hotspot"], errors="raise").to_numpy()
        if not np.array_equal(expected, supplied):
            raise ValueError(f"{label} hotspot labels disagree with threshold 3")
    return out


def prepare_features(
    area_week,
    *,
    history=None,
    boundaries_path=DEFAULT_BOUNDARIES,
    latest_only=True,
    eligible_only=True,
    drop_incomplete=True,
):
    """Build the 11 frozen Random Forest features from Member 1's area-week data.

    Args:
      area_week: DataFrame/CSV of planning_area, week_start, n_localities,
                 optional hotspot (3+). Contains observed weeks only.
      history: optional *earlier* area-week DataFrame/CSV, needed if area_week
               contains fewer than five prior weeks per area. In overlaps,
               area_week is authoritative.
      boundaries_path: URA planning-area GeoJSON used during modelling.
      latest_only: return the most recent observation week, by default.
      eligible_only: return only areas without a hotspot in weeks t-2..t.
      drop_incomplete: discard rows lacking any of the 11 model features;
                       otherwise raise instead of handing NaN to predict().

    Returns:
      DataFrame including planning_area, week_start, target_week, new_eligible,
      and MODEL_FEATURES, with unscaled numeric features ready for predict(df).
      Does not use next week's label or calculate a next-week outcome.

    IMPORTANT: Supply *all* residential areas for each observed week, including
    zero-case areas. Geographical features would otherwise be incorrect.
    """
    current = _read_area_week(area_week, "area_week")
    if current.empty:
        raise ValueError("area_week is empty")
    if history is not None:
        old = _read_area_week(history, "history")
        combined = pd.concat([old, current], ignore_index=True)
        # Use current week's source if data sources overlap.
        combined = combined.drop_duplicates(
            ["planning_area", "week_start"], keep="last"
        )
    else:
        combined = current.copy()

    areas = residential_only(load_planning_areas(boundaries_path))
    area_names = set(areas["planning_area"])
    unknown = sorted(set(combined["planning_area"]) - area_names)
    if unknown:
        raise ValueError(f"Unknown/non-residential planning areas: {unknown}")

    present = sorted(combined["planning_area"].unique())
    expected = set(present)
    # Check that the observed weekly snapshots cover every modelled area.
    # If a whole week is missing, we preserve it as NaN rather than pretending 0 cases.
    week_counts = combined.groupby("week_start")["planning_area"].nunique()
    partial = week_counts[week_counts != len(present)]
    if not partial.empty:
        raise ValueError(
            "Incomplete area-week snapshot(s); provide all areas, including zeros: "
            + ", ".join(str(x.date()) for x in partial.index[:8])
        )
    areas = areas[areas["planning_area"].isin(expected)].copy()
    if len(areas) != len(present):
        raise ValueError("Not all input areas have boundary polygons")

    timeline = pd.date_range(
        combined["week_start"].min(), combined["week_start"].max(), freq="W-MON"
    )
    index = pd.MultiIndex.from_product(
        [present, timeline], names=["planning_area", "week_start"]
    )
    t = (
        combined.set_index(["planning_area", "week_start"])
        .reindex(index)
        .reset_index()
        .sort_values(["planning_area", "week_start"])
    )
    t["hot"] = np.where(
        t["n_localities"].isna(), np.nan, (t["n_localities"] >= 3).astype(float)
    )
    g = t.groupby("planning_area", sort=False)
    for lag in range(1, 5):
        t[f"cases_lag{lag}"] = g["n_localities"].shift(lag)
    for lag in (3, 4):
        t[f"hot_lag{lag}"] = g["hot"].shift(lag)

    # Three *consecutive calendar weeks*: missing snapshots make a row ineligible.
    h0 = t["hot"]
    h1 = g["hot"].shift(1)
    h2 = g["hot"].shift(2)
    t["new_eligible"] = h0.eq(0) & h1.eq(0) & h2.eq(0)

    dist = build_distance_table(areas)
    t = add_distance_features(t, dist)
    # Exact frozen formula audited during notebook's 2020 test.
    iso_week = t["week_start"].dt.isocalendar().week.astype(float)
    angle = 2 * np.pi * iso_week * 7 / 365.2425
    t["week_sin"] = np.sin(angle)
    t["week_cos"] = np.cos(angle)
    t["target_week"] = t["week_start"] + pd.Timedelta(days=7)

    # Only output observed rows; the missing calendar weeks remain in history.
    observed = pd.MultiIndex.from_frame(combined[["planning_area", "week_start"]])
    t = t[pd.MultiIndex.from_frame(t[["planning_area", "week_start"]]).isin(observed)]
    if latest_only:
        t = t.loc[t["week_start"].eq(current["week_start"].max())]
    else:
        # Never return historical context-only weeks when current input was supplied.
        current_idx = pd.MultiIndex.from_frame(current[["planning_area", "week_start"]])
        t = t[
            pd.MultiIndex.from_frame(t[["planning_area", "week_start"]]).isin(
                current_idx
            )
        ]
    if eligible_only:
        t = t.loc[t["new_eligible"]]
    complete = np.isfinite(t[MODEL_FEATURES].to_numpy(dtype=float)).all(axis=1)
    if not complete.all():
        if not drop_incomplete:
            raise ValueError(f"{(~complete).sum()} rows lack required feature history")
        t = t.loc[complete]
    return t[
        ["planning_area", "week_start", "target_week", "new_eligible", *MODEL_FEATURES]
    ].reset_index(drop=True)


def load_artifacts(artifact_dir=ARTIFACT_DIR):
    """Load trusted frozen model and training-derived standardisation."""
    artifact_dir = Path(artifact_dir)
    with open(artifact_dir / "model_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    with np.load(artifact_dir / "preprocessing.npz", allow_pickle=False) as data:
        mean, std = data["mean"].copy(), data["std"].copy()
    with open(artifact_dir / "tuned_random_forest.pkl", "rb") as f:
        model = pickle.load(f)  # only load from a trusted teammate/source
    return model, mean, std, metadata


def predict(df, artifact_dir=ARTIFACT_DIR):
    """Return a one-dimensional array of next-week hotspot probabilities."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    model, mean, std, metadata = load_artifacts(artifact_dir)
    features = metadata["feature_names"]
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[features].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Input features contain missing or infinite values")
    if len(features) != len(mean) or len(mean) != len(std):
        raise ValueError("Preprocessing dimensions do not match")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid preprocessing parameters")
    probabilities = np.asarray(model.predict_proba((X - mean) / std)).reshape(-1)
    if len(probabilities) != len(df) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction output")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1")
    return probabilities


def rank_weekly_alerts(df, budget=5):
    """Return up to five highest-risk eligible areas for each target week."""
    required = ["planning_area", "target_week", "new_eligible", "predicted_probability"]
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if (
        not isinstance(budget, (int, np.integer))
        or isinstance(budget, (bool, np.bool_))
        or budget < 1
    ):
        raise ValueError("budget must be a positive integer")
    if (
        df[required].isna().any().any()
        or not df["new_eligible"].isin([True, False]).all()
    ):
        raise ValueError("Invalid or missing ranking values")
    if df.duplicated(["planning_area", "target_week"]).any():
        raise ValueError("Duplicate planning area and target week")
    ranked = df.loc[df["new_eligible"]].copy()
    ranked["predicted_probability"] = pd.to_numeric(
        ranked["predicted_probability"], errors="raise"
    )
    if (
        not np.isfinite(ranked["predicted_probability"]).all()
        or not ranked["predicted_probability"].between(0, 1).all()
    ):
        raise ValueError("Invalid predicted probabilities")
    ranked = ranked.sort_values(
        ["target_week", "predicted_probability", "planning_area"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ranked = ranked.groupby("target_week", sort=False).head(budget).copy()
    ranked["alert_rank"] = ranked.groupby("target_week").cumcount() + 1
    return ranked.reset_index(drop=True)
