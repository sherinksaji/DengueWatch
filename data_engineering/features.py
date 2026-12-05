"""
DengueWatch feature table, shared by training, the frozen model check, serving and the dashboard.

One copy of the feature code means the model sees the same inputs in production as in training
(no "training-serving skew").

Columns built for every area x week t (only data up to week t is used):
  n_localities                case locations in week t
  cases_lag1 .. cases_lag4    case locations in weeks t-1 .. t-4
  hot_lag1 .. hot_lag4        hotspot (1/0) in weeks t-1 .. t-4
  nearest_hot_km, hot_neighbours   from distance_features (needs the boundaries)
  week_sin, week_cos          season, from the week of the year (see WEEK_BASIS)
  y_next, target_week, new_eligible, hot, ...   from simple_forecasts
Gap weeks stay missing (NaN): rows with a missing feature are not scored, never filled with 0.

FROZEN_FEATURES is the frozen Tuned Random Forest's input list (artifacts/model_metadata.json),
in the same order.

week_sin / week_cos: angle = 2*pi * ISO week of week_start * 7 / 365.2425, the frozen formula in
Member 2's inference.prepare_features. check_handover.py still tests the alternatives against the
model's saved training means, and records the one that matches in feature_config.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import data_engineering.simple_forecasts as sf
import data_engineering.distance_features as dfx

FROZEN_FEATURES = [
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
SPATIAL = ["nearest_hot_km", "hot_neighbours"]

# candidate definitions of the season features: (which week, how the angle is measured)
WEEK_BASES = {
    "week_start_iso_365.2425": (
        "week_start",
        "iso",
        365.2425 / 7,
    ),  # Member 2's frozen formula (inference.py)
    "week_start_iso52": ("week_start", "iso", 52.0),
    "week_start_iso52.18": ("week_start", "iso", 365.25 / 7),
    "week_start_doy": ("week_start", "doy", 365.25),
    "target_week_iso52": ("target_week", "iso", 52.0),
    "target_week_iso52.18": ("target_week", "iso", 365.25 / 7),
    "target_week_doy": ("target_week", "doy", 365.25),
}
CONFIG = Path(__file__).resolve().parent / "data" / "feature_config.json"


def default_week_basis() -> str:
    try:
        return json.loads(CONFIG.read_text())["week_basis"]
    except (OSError, ValueError, KeyError):
        return "week_start_iso_365.2425"


def load_table(paths) -> pd.DataFrame:
    """Read one or more area x week tables; later files win where weeks overlap (as in notebook 02)."""
    found = [p for p in paths if Path(p).exists()]
    if not found:
        raise FileNotFoundError(f"None of these tables exist: {list(paths)}")
    t = pd.concat([pd.read_csv(p) for p in found])
    t["planning_area"] = t["planning_area"].str.strip().str.upper()
    return t.drop_duplicates(["planning_area", "week_start"], keep="last")


def add_season(t: pd.DataFrame, basis: str) -> pd.DataFrame:
    col, kind, period = WEEK_BASES[basis]
    d = pd.to_datetime(t[col])
    x = (
        d.dt.isocalendar().week.astype(float)
        if kind == "iso"
        else d.dt.dayofyear.astype(float)
    )
    t["week_sin"] = np.sin(2 * np.pi * x / period)
    t["week_cos"] = np.cos(2 * np.pi * x / period)
    return t


def build_features(
    table: pd.DataFrame, areas=None, threshold: int = 3, week_basis: str | None = None
) -> pd.DataFrame:
    t = sf.add_forecasts(sf.complete_weeks(table, threshold))
    if areas is not None:

        t = dfx.add_distance_features(t, dfx.build_distance_table(areas))
    t = t.sort_values(["planning_area", "week_start"]).reset_index(drop=True)
    g = t.groupby("planning_area")
    for k in range(1, 5):
        t[f"cases_lag{k}"] = g["n_localities"].shift(k)
        t[f"hot_lag{k}"] = g["hot"].shift(k)
    return add_season(t, week_basis or default_week_basis())


print("Hello World: features.py")
