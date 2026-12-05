from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from modelling.inference import (
    prepare_features,
    predict,
    rank_weekly_alerts,
)

app = FastAPI(
    title="DengueWatch API",
    description="One-week-ahead dengue hotspot prediction",
    version="1.0.0",
)

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Change this to your actual area-week CSV path.
DATA_PATH = PROJECT_DIR / "data" / "area_week_2020.csv"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict")
def predict_hotspots(
    target_week: str = Query(
        ...,
        description="Target week in YYYY-MM-DD format (Monday)",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
):
    try:
        target_week = date.fromisoformat(target_week)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid calendar date",
        )
    # The model predicts weekly outcomes, Monday to Sunday.
    if target_week.weekday() != 0:
        raise HTTPException(
            status_code=422,
            detail="target_week must be a Monday",
        )

    if not DATA_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Area-week dataset is unavailable",
        )

    # Step 1: Engineer features using historical data.
    features = prepare_features(
        DATA_PATH,
        latest_only=False,
    )
    if features.empty:
        raise HTTPException(
            status_code=503,
            detail="No features could be generated",
        )

    required_columns = [
        "planning_area",
        "week_start",
        "target_week",
        "new_eligible",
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

    missing_columns = set(required_columns) - set(features.columns)

    if missing_columns:
        raise HTTPException(
            status_code=503,
            detail=f"Missing required columns: {sorted(missing_columns)}",
        )

    # Step 2: Select the requested target week.
    available_weeks = pd.to_datetime(features["target_week"]).dt.date
    print(features.columns)

    min_week = available_weeks.min()
    max_week = available_weeks.max()

    if not min_week <= target_week <= max_week:
        raise HTTPException(
            status_code=422,
            detail=(f"target_week must be between " f"{min_week} and {max_week}"),
        )
    selected = features.loc[
        pd.to_datetime(features["target_week"]).dt.date == target_week
    ].copy()

    if selected.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No eligible predictions for {target_week}",
        )

    if selected["planning_area"].duplicated().any():
        raise HTTPException(
            status_code=503,
            detail="Duplicate planning areas detected",
        )

    model_inputs = selected[required_columns]

    if model_inputs.isna().any().any():
        raise HTTPException(
            status_code=503,
            detail="Missing values in model features",
        )
    numerical_columns = [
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

    numerical_model_inputs = selected[numerical_columns]

    try:
        numerical_values = numerical_model_inputs.to_numpy(dtype=float)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=503,
            detail="Non-numeric values detected in model features",
        )

    if not np.isfinite(numerical_values).all():
        raise HTTPException(
            status_code=503,
            detail="Invalid numerical values in model features",
        )
    probabilities = np.asarray(predict(selected))

    if probabilities.shape != (len(selected),):
        raise HTTPException(
            status_code=500,
            detail="Invalid prediction dimensions",
        )

    if not np.isfinite(probabilities).all():
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid probabilities",
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise HTTPException(
            status_code=500,
            detail="Predicted probabilities outside valid range",
        )

    selected["predicted_probability"] = probabilities

    # Step 4: Rank top 5 highest-risk areas.
    alerts = rank_weekly_alerts(selected, budget=5)
    if len(alerts) > 5:
        raise HTTPException(
            status_code=500,
            detail="Weekly alert budget exceeded",
        )

    if alerts["planning_area"].duplicated().any():
        raise HTTPException(
            status_code=500,
            detail="Duplicate alerts generated",
        )

    # Step 5: Return JSON-compatible output.
    def records(df, columns):
        return df[columns].to_dict(orient="records")

    return {
        "target_week": target_week.isoformat(),
        "observation_week": (target_week - timedelta(days=7)).isoformat(),
        "predictions": records(
            selected,
            ["planning_area", "predicted_probability"],
        ),
        "alerts": records(
            alerts,
            [
                "alert_rank",
                "planning_area",
                "predicted_probability",
            ],
        ),
    }
