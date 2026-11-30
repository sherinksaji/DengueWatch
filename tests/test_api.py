import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from unittest.mock import patch

import api.main as api

client = TestClient(api.app)

VALID_WEEK = "2020-06-01"


# =====================================================
# Fixtures
# =====================================================


@pytest.fixture
def sample_features():
    """Generate a valid feature dataset for testing."""

    return pd.DataFrame(
        {
            "planning_area": ["Woodlands", "Yishun", "Tampines"],
            "week_start": ["2020-05-25"] * 3,
            "target_week": ["2020-06-01"] * 3,
            "new_eligible": [True, True, True],
            "n_localities": [2, 1, 3],
            "cases_lag1": [2, 3, 4],
            "cases_lag2": [1, 2, 3],
            "cases_lag3": [0, 1, 2],
            "cases_lag4": [1, 0, 2],
            "hot_lag3": [0, 0, 0],
            "hot_lag4": [0, 0, 0],
            "nearest_hot_km": [1.5, 2.0, 3.0],
            "hot_neighbours": [1, 2, 0],
            "week_sin": [0.5, 0.5, 0.5],
            "week_cos": [0.8, 0.8, 0.8],
        }
    )


@pytest.fixture
def sample_alerts():
    """Generate valid ranked alerts."""

    return pd.DataFrame(
        {
            "alert_rank": [1, 2, 3],
            "planning_area": ["Woodlands", "Tampines", "Yishun"],
            "predicted_probability": [0.9, 0.7, 0.5],
        }
    )


@pytest.fixture
def mock_pipeline(sample_features, sample_alerts):
    """Mock external dependencies of the API."""

    with (
        patch.object(api.Path, "is_file", return_value=True),
        patch.object(
            api, "prepare_features", return_value=sample_features
        ) as mock_features,
        patch.object(
            api, "predict", return_value=np.array([0.9, 0.5, 0.7])
        ) as mock_predict,
        patch.object(
            api, "rank_weekly_alerts", return_value=sample_alerts
        ) as mock_alerts,
    ):
        yield {
            "features": mock_features,
            "predict": mock_predict,
            "alerts": mock_alerts,
        }


# =====================================================
# 1. Health endpoint
# =====================================================


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# =====================================================
# 2. User input validation
# =====================================================


def test_missing_target_week():
    response = client.get("/predict")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_date",
    [
        "hello",
        "2020/06/01",
        "01-06-2020",
        "2020-6-1",
        "20200601",
        "",
    ],
)
def test_invalid_date_format(invalid_date):
    response = client.get("/predict", params={"target_week": invalid_date})

    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_date",
    [
        "2020-02-30",
        "2020-13-01",
        "2020-00-01",
        "2021-02-29",
    ],
)
def test_invalid_calendar_date(invalid_date):
    response = client.get("/predict", params={"target_week": invalid_date})

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid calendar date"


@pytest.mark.parametrize(
    "non_monday",
    [
        "2020-06-02",
        "2020-06-03",
        "2020-06-04",
        "2020-06-05",
        "2020-06-06",
        "2020-06-07",
    ],
)
def test_target_week_not_monday(non_monday):
    response = client.get("/predict", params={"target_week": non_monday})

    assert response.status_code == 422
    assert response.json()["detail"] == ("target_week must be a Monday")


@pytest.mark.parametrize(
    "out_of_range",
    [
        "2019-06-03",
        "2025-06-02",
    ],
)
def test_date_outside_dataset(mock_pipeline, out_of_range):
    response = client.get("/predict", params={"target_week": out_of_range})

    assert response.status_code == 422
    assert "target_week must be between" in (response.json()["detail"])


def test_week_not_available(mock_pipeline, sample_features):
    # Available weeks: June 1 and June 15.
    # June 8 is within the range but missing.

    features = sample_features.copy()
    features.loc[2, "target_week"] = "2020-06-15"

    mock_pipeline["features"].return_value = features

    response = client.get("/predict", params={"target_week": "2020-06-08"})

    assert response.status_code == 404
    assert "No eligible predictions" in response.json()["detail"]


# =====================================================
# 3. Dataset validation
# =====================================================


def test_missing_dataset():
    with patch.object(api.Path, "is_file", return_value=False):
        response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert response.json()["detail"] == ("Area-week dataset is unavailable")


def test_empty_features(mock_pipeline):
    mock_pipeline["features"].return_value = pd.DataFrame()

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert response.json()["detail"] == ("No features could be generated")


@pytest.mark.parametrize(
    "missing_column",
    [
        "planning_area",
        "target_week",
        "cases_lag1",
        "nearest_hot_km",
        "week_sin",
    ],
)
def test_missing_required_columns(mock_pipeline, sample_features, missing_column):
    mock_pipeline["features"].return_value = sample_features.drop(
        columns=[missing_column]
    )

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert missing_column in response.json()["detail"]


def test_duplicate_planning_areas(mock_pipeline, sample_features):
    features = sample_features.copy()
    features.loc[1, "planning_area"] = "Woodlands"

    mock_pipeline["features"].return_value = features

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert response.json()["detail"] == ("Duplicate planning areas detected")


def test_missing_feature_values(mock_pipeline, sample_features):
    features = sample_features.copy()
    features.loc[0, "cases_lag1"] = np.nan

    mock_pipeline["features"].return_value = features

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert response.json()["detail"] == ("Missing values in model features")


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.inf,
        -np.inf,
    ],
)
def test_infinite_feature_values(mock_pipeline, sample_features, invalid_value):
    features = sample_features.copy()
    features.loc[0, "nearest_hot_km"] = invalid_value

    mock_pipeline["features"].return_value = features

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503
    assert response.json()["detail"] == ("Invalid numerical values in model features")


# =====================================================
# 4. Model output validation
# =====================================================


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([]),
        np.array([0.5]),
        np.array([0.1, 0.2, 0.3, 0.4]),
        np.array([[0.9], [0.5], [0.7]]),
    ],
)
def test_invalid_prediction_dimensions(mock_pipeline, probabilities):
    mock_pipeline["predict"].return_value = probabilities

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 500
    assert response.json()["detail"] == ("Invalid prediction dimensions")


@pytest.mark.parametrize(
    "invalid_probability",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_probabilities(mock_pipeline, invalid_probability):
    mock_pipeline["predict"].return_value = np.array([0.9, invalid_probability, 0.7])

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 500
    assert response.json()["detail"] == ("Model returned invalid probabilities")


@pytest.mark.parametrize(
    "invalid_probability",
    [
        -0.1,
        1.1,
    ],
)
def test_probabilities_outside_range(mock_pipeline, invalid_probability):
    mock_pipeline["predict"].return_value = np.array([0.9, invalid_probability, 0.7])

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 500
    assert response.json()["detail"] == ("Predicted probabilities outside valid range")


# =====================================================
# 5. Alert policy validation
# =====================================================


def test_alert_budget_exceeded(mock_pipeline):
    mock_pipeline["alerts"].return_value = pd.DataFrame(
        {
            "alert_rank": [1, 2, 3, 4, 5, 6],
            "planning_area": [
                "Area A",
                "Area B",
                "Area C",
                "Area D",
                "Area E",
                "Area F",
            ],
            "predicted_probability": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        }
    )

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 500
    assert response.json()["detail"] == ("Weekly alert budget exceeded")


def test_duplicate_alerts(mock_pipeline, sample_alerts):
    alerts = sample_alerts.copy()
    alerts.loc[1, "planning_area"] = "Woodlands"

    mock_pipeline["alerts"].return_value = alerts

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 500
    assert response.json()["detail"] == ("Duplicate alerts generated")


# =====================================================
# 6. Successful prediction
# =====================================================


def test_successful_prediction(mock_pipeline):
    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 200

    data = response.json()

    assert data["target_week"] == "2020-06-01"
    assert data["observation_week"] == "2020-05-25"

    assert len(data["predictions"]) == 3
    assert len(data["alerts"]) == 3

    assert all(0 <= item["predicted_probability"] <= 1 for item in data["predictions"])

    assert data["alerts"][0]["planning_area"] == "Woodlands"

    mock_pipeline["features"].assert_called_once()
    mock_pipeline["predict"].assert_called_once()
    mock_pipeline["alerts"].assert_called_once()

    assert mock_pipeline["alerts"].call_args.kwargs["budget"] == 5


def test_boundary_probabilities(mock_pipeline):
    """Probabilities of exactly 0 and 1 are valid."""

    mock_pipeline["predict"].return_value = np.array([0.0, 0.5, 1.0])

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 200


def test_invalid_input_skips_inference(mock_pipeline):
    response = client.get("/predict", params={"target_week": "hello"})

    assert response.status_code == 422

    mock_pipeline["features"].assert_not_called()
    mock_pipeline["predict"].assert_not_called()
    mock_pipeline["alerts"].assert_not_called()


def test_invalid_features_skip_inference(mock_pipeline):
    mock_pipeline["features"].return_value = pd.DataFrame()

    response = client.get("/predict", params={"target_week": VALID_WEEK})

    assert response.status_code == 503

    mock_pipeline["predict"].assert_not_called()
    mock_pipeline["alerts"].assert_not_called()


@pytest.mark.parametrize(
    "invalid_value",
    ["abc", "Woodlands", "unknown", ""],
)
def test_non_numeric_feature_values(
    mock_pipeline,
    sample_features,
    invalid_value,
):
    features = sample_features.copy()

    features["cases_lag1"] = features["cases_lag1"].astype(object)
    features.loc[0, "cases_lag1"] = invalid_value

    mock_pipeline["features"].return_value = features

    response = client.get(
        "/predict",
        params={"target_week": VALID_WEEK},
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Non-numeric values detected in model features"
    )

    mock_pipeline["predict"].assert_not_called()
