"""
Tests for the Streamlit dashboard in front-end/app.py.

The dashboard is run with Streamlit's AppTest, and the API call
(requests.get) is replaced by a fake answer, so no server is needed.
"""
import datetime as dt
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "front-end" / "app.py")

# A small answer in the same shape as GET /predict returns.
FAKE_ANSWER = {
    "target_week": "2020-03-23",
    "observation_week": "2020-03-16",
    "predictions": [
        {"planning_area": "CHANGI", "predicted_probability": 0.0168},
        {"planning_area": "ORCHARD", "predicted_probability": 0.1326},
        {"planning_area": "OUTRAM", "predicted_probability": 0.0892},
        {"planning_area": "RIVER VALLEY", "predicted_probability": 0.0777},
        {"planning_area": "ROCHOR", "predicted_probability": 0.0742},
        {"planning_area": "SEMBAWANG", "predicted_probability": 0.0709},
        {"planning_area": "TAMPINES", "predicted_probability": 0.0604},
    ],
    "alerts": [
        {"alert_rank": 1, "planning_area": "ORCHARD", "predicted_probability": 0.1326},
        {"alert_rank": 2, "planning_area": "OUTRAM", "predicted_probability": 0.0892},
        {"alert_rank": 3, "planning_area": "RIVER VALLEY", "predicted_probability": 0.0777},
        {"alert_rank": 4, "planning_area": "ROCHOR", "predicted_probability": 0.0742},
        {"alert_rank": 5, "planning_area": "SEMBAWANG", "predicted_probability": 0.0709},
    ],
}


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    """The app caches API answers; start every test with an empty cache."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_app():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_page_shows_the_forecast():
    with patch("requests.get", return_value=FakeResponse(FAKE_ANSWER)):
        at = run_app()

    assert not at.exception
    assert not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Forecast week"] == "2020-03-23"
    assert metrics["Based on data up to"] == "2020-03-16"
    assert metrics["Areas checked"] == "7"
    assert metrics["Highest risk"] == "Orchard (13%)"


def test_top5_table_is_in_rank_order():
    with patch("requests.get", return_value=FakeResponse(FAKE_ANSWER)):
        at = run_app()

    table = at.dataframe[0].value
    assert len(table) == 5
    assert list(table["Rank"]) == [1, 2, 3, 4, 5]
    assert list(table["Area"]) == ["Orchard", "Outram", "River Valley", "Rochor", "Sembawang"]
    assert list(table["Chance"])[0] == "13.3%"


def test_week_picker_offers_the_17_valid_mondays():
    with patch("requests.get", return_value=FakeResponse(FAKE_ANSWER)):
        at = run_app()

    picker = at.sidebar.selectbox[0]
    assert len(picker.options) == 17
    assert picker.value == dt.date(2020, 3, 23)


def test_choosing_a_week_asks_the_api_for_that_week():
    with patch("requests.get", return_value=FakeResponse(FAKE_ANSWER)) as fake_get:
        at = run_app()
        at.sidebar.selectbox[0].set_value(dt.date(2020, 5, 4)).run()

    assert not at.exception
    weeks_asked = [call.kwargs["params"]["target_week"] for call in fake_get.call_args_list]
    assert weeks_asked[-1] == "2020-05-04"
    assert all(dt.date.fromisoformat(w).weekday() == 0 for w in weeks_asked)


def test_friendly_message_when_api_is_down():
    with patch("requests.get", side_effect=requests.ConnectionError("refused")):
        at = run_app()

    assert not at.exception
    assert len(at.error) == 1
    assert "Can't reach the API" in at.error[0].value
    assert len(at.metric) == 0  # nothing else is drawn


def test_api_rejection_is_shown_to_the_user():
    rejected = FakeResponse(status_code=404, text='{"detail":"No eligible predictions for 2020-03-23"}')
    with patch("requests.get", return_value=rejected):
        at = run_app()

    assert not at.exception
    assert len(at.error) == 1
    assert "404" in at.error[0].value
    assert "No eligible predictions" in at.error[0].value


def test_api_address_can_be_set_by_environment(monkeypatch):
    monkeypatch.setenv("DENGUEWATCH_API_URL", "http://example.test/predict")
    with patch("requests.get", return_value=FakeResponse(FAKE_ANSWER)) as fake_get:
        at = run_app()

    assert at.sidebar.text_input[0].value == "http://example.test/predict"
    assert fake_get.call_args.args[0] == "http://example.test/predict"
