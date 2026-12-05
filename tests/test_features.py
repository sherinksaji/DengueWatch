"""Layer 2: features and labels.

A mistake here inflates or deflates every result downstream, so these tests check:
  A. the label and eligibility rules on small hand-made examples with known answers
  B. lags, season and spatial features on hand-made examples
  C. no leakage: features for week t never change when later weeks change
  D. no training-serving skew: training code (features.py) and serving code
     (inference.prepare_features) build identical features, and both match the
     statistics saved with the frozen model
  E. the feature list is the same everywhere

Run:  python -m pytest -q tests/test_features.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from data_engineering import distance_features as dfx
from data_engineering import features as fx
from data_engineering import geo_pipeline as gp
from modelling import inference
from evaluation import serve_batch as sb
from data_engineering import simple_forecasts as sf

ROOT = Path(__file__).resolve().parents[1]
TABLES = [
    ROOT / "data" / "area_week_sgcharts.csv",
    ROOT / "data" / "area_week_2020.csv",
]
BOUNDARIES = ROOT / "data" / "raw" / "planning_areas.geojson"
ARTIFACTS = ROOT / "artifacts"
FEATS = fx.FROZEN_FEATURES


# helpers
def weekly(counts, area="A", start="2019-01-07"):
    """One area's weekly counts as an area-week table. None = week with no snapshot."""
    weeks = pd.date_range(start, periods=len(counts), freq="W-MON")
    rows = [
        {"planning_area": area, "week_start": w.strftime("%Y-%m-%d"), "n_localities": c}
        for w, c in zip(weeks, counts)
        if c is not None
    ]
    return pd.DataFrame(rows)


def build(counts, threshold=3):
    """Completed weeks + label + simple forecasts for one toy area."""
    return sf.add_forecasts(sf.complete_weeks(weekly(counts), threshold)).reset_index(
        drop=True
    )


# real data, built once
@pytest.fixture(scope="module")
def areas():
    return gp.residential_only(gp.load_planning_areas(BOUNDARIES))


@pytest.fixture(scope="module")
def table(areas):
    t = fx.load_table(TABLES)
    return t[t["planning_area"].isin(set(areas["planning_area"]))]


@pytest.fixture(scope="module")
def built(table, areas):
    return fx.build_features(table, areas)


# A. label and eligibility
def test_hotspot_threshold_is_three():
    t = build([0, 2, 3, 10])
    assert t["hot"].tolist() == [0, 0, 1, 1]


def test_missing_week_is_unknown_not_zero():
    t = build([5, None, 0])
    assert t["n_localities"].isna().iloc[1]
    assert np.isnan(t["hot"].iloc[1])


def test_target_is_next_weeks_status():
    t = build([0, 0, 4, 0])
    assert t["y_next"].iloc[:3].tolist() == [0, 1, 0]
    assert np.isnan(t["y_next"].iloc[3]), "the last week has no next week to predict"
    assert (t["target_week"] - t["week_start"]).dt.days.eq(7).all()


def test_target_is_unknown_when_next_week_is_missing():
    t = build([0, 0, None, 0])
    assert np.isnan(t["y_next"].iloc[1])


@pytest.mark.parametrize(
    "counts, expected",
    [
        # eligible = no hotspot in weeks t, t-1 and t-2 (all three observed)
        ([0, 0, 0, 0, 0], [False, False, True, True, True]),  # needs 3 weeks of history
        (
            [3, 0, 0, 0, 0],
            [False, False, False, True, True],
        ),  # hotspot in t-2 blocks week t
        (
            [0, 0, 0, 5, 0],
            [False, False, True, False, False],
        ),  # a hotspot blocks the next 2 weeks too
        ([2, 2, 2, 2], [False, False, True, True]),  # 2 localities is not a hotspot
    ],
)
def test_new_hotspot_eligibility(counts, expected):
    assert build(counts)["new_eligible"].tolist() == expected


def test_gap_week_makes_area_ineligible():
    """Unknown status in t-2..t means we cannot say the area was quiet."""
    t = build([0, 0, None, 0, 0, 0])
    assert t["new_eligible"].tolist() == [False, False, False, False, False, True]


# B. individual features
def test_case_and_hot_lags_follow_calendar_weeks():
    t = fx.build_features(weekly([1, 2, 3, None, 5, 6]), areas=None)
    assert t["cases_lag1"].tolist()[1:3] == [1, 2]
    assert np.isnan(
        t["cases_lag1"].iloc[4]
    ), "lag across a gap week must be missing, not the week before the gap"
    assert t["cases_lag2"].iloc[4] == 3
    assert t["cases_lag4"].iloc[5] == 2
    assert t["hot_lag3"].iloc[5] == 1  # week index 2 had 3 localities
    assert t["hot_lag4"].iloc[5] == 0


def test_same_week_last_year_is_52_weeks_before_target():
    t = build(list(range(60)))
    i = 55  # target week i+1; a year earlier is i+1-52
    assert t["hot_last_year"].iloc[i] == t["hot"].iloc[i + 1 - 52]


def test_season_features():
    t = fx.build_features(weekly([0] * 60), areas=None)
    assert t["week_sin"].between(-1, 1).all() and t["week_cos"].between(-1, 1).all()
    assert np.allclose(t["week_sin"] ** 2 + t["week_cos"] ** 2, 1)
    same_iso_week = t.groupby(t["week_start"].dt.isocalendar().week)
    assert (
        same_iso_week["week_sin"].nunique() == 1
    ).all(), "same week of year must give the same season value"


def test_season_definition_matches_frozen_model():
    assert fx.default_week_basis() == "week_start_iso_365.2425"
    assert json.loads(fx.CONFIG.read_text())["week_basis"] == "week_start_iso_365.2425"


@pytest.fixture(scope="module")
def toy_map():
    """A and B touch; C is 10 km away. Coordinates in metres (like SVY21)."""
    areas = pd.DataFrame(
        {
            "planning_area": ["A", "B", "C"],
            "geometry": [
                box(0, 0, 1000, 1000),
                box(1000, 0, 2000, 1000),
                box(12000, 0, 13000, 1000),
            ],
        }
    )
    return dfx.build_distance_table(areas)


def toy_week(hot):
    return pd.DataFrame(
        {
            "planning_area": list(hot),
            "week_start": pd.Timestamp("2019-01-07"),
            "hot": list(hot.values()),
        }
    )


def test_distance_table(toy_map):
    d = toy_map.set_index(["from_area", "to_area"])["edge_km"]
    assert d[("A", "B")] == 0
    assert d[("A", "C")] == pytest.approx(11.0)
    assert d[("B", "C")] == pytest.approx(10.0)
    assert ("A", "A") not in d.index


def test_spatial_features(toy_map):
    out = dfx.add_distance_features(
        toy_week({"A": 0, "B": 1, "C": 0}), toy_map
    ).set_index("planning_area")
    assert out.loc["A", "nearest_hot_km"] == 0 and out.loc["A", "hot_neighbours"] == 1
    assert (
        out.loc["C", "nearest_hot_km"] == pytest.approx(10.0)
        and out.loc["C", "hot_neighbours"] == 0
    )
    # B is the hotspot; it is not its own neighbour, and no OTHER area is hot -> capped distance
    assert (
        out.loc["B", "nearest_hot_km"] == dfx.CAP_KM
        and out.loc["B", "hot_neighbours"] == 0
    )


def test_spatial_features_when_nothing_is_hot(toy_map):
    out = dfx.add_distance_features(toy_week({"A": 0, "B": 0, "C": 0}), toy_map)
    assert (out["nearest_hot_km"] == dfx.CAP_KM).all()
    assert (out["hot_neighbours"] == 0).all()


def test_neighbour_rule_is_50_metres():
    assert dfx.TOUCH_KM == 0.05


# C. no leakage
def test_label_is_not_a_feature():
    forbidden = {
        "y_next",
        "hot",
        "target_week",
        "hot_last_year",
        "new_eligible",
        "hotspot",
    }
    assert not forbidden & set(FEATS)


def test_features_do_not_change_when_the_future_changes(table, areas):
    """Rebuild with every week after the cut-off scrambled: features up to the cut-off must not move."""
    cut = pd.Timestamp("2018-06-04")
    rng = np.random.default_rng(0)
    future = pd.to_datetime(table["week_start"]) > cut
    scrambled = table.copy()
    scrambled.loc[future, "n_localities"] = rng.integers(0, 50, future.sum())
    a = fx.build_features(table, areas)
    b = fx.build_features(scrambled, areas)
    past = a["week_start"] <= cut
    pd.testing.assert_frame_equal(
        a.loc[past, FEATS + ["new_eligible"]],
        b.loc[past, FEATS + ["new_eligible"]],
        check_exact=True,
    )
    # sanity: the scramble did reach the label of the last week before the cut-off
    assert not a.loc[past, "y_next"].equals(b.loc[past, "y_next"])


def test_serving_features_do_not_change_when_the_future_changes(table):
    cut = pd.Timestamp("2019-03-04")
    upto = table[pd.to_datetime(table["week_start"]) <= cut]
    full = inference.prepare_features(table, latest_only=False, eligible_only=False)
    trunc = inference.prepare_features(upto, latest_only=False, eligible_only=False)
    full = full[full["week_start"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(full, trunc.reset_index(drop=True))


# D. no training-serving skew
def test_training_and_serving_build_identical_features(built, table):
    serve = inference.prepare_features(table, latest_only=False, eligible_only=False)
    train = built.dropna(subset=FEATS)
    train = train[train["week_start"].isin(serve["week_start"])]
    key = ["planning_area", "week_start"]
    m = train.merge(serve, on=key, suffixes=("_train", "_serve"))
    assert (
        len(m) == len(serve) == len(train) > 8000
    ), "the two pipelines should produce the same rows"
    for f in FEATS + ["new_eligible"]:
        assert np.allclose(
            m[f + "_train"].astype(float), m[f + "_serve"].astype(float), atol=1e-12
        ), f


def test_rebuilt_training_features_match_the_frozen_model(built):
    """Mean and spread of each feature on the 2014-17 training rows equal the values saved at training time."""
    with np.load(ARTIFACTS / "preprocessing.npz") as d:
        mean, std = d["mean"], d["std"]
    X = sb.training_rows(built, FEATS, eligible_only=True)[FEATS].to_numpy(float)
    assert np.allclose(
        X.mean(axis=0), mean, atol=1e-4
    ), "feature means differ from training"
    ours = X.std(axis=0, ddof=1)
    if not np.allclose(ours, std, atol=1e-4):
        ours = X.std(axis=0, ddof=0)
    assert np.allclose(ours, std, atol=1e-4), "feature spreads differ from training"


def test_validation_rows_reproduce_the_handover(built):
    val = built[
        built["target_week"].dt.year.between(2018, 2019)
        & built["y_next"].notna()
        & built["new_eligible"]
    ].dropna(subset=FEATS)
    assert len(val) == 1940
    assert int(val["y_next"].sum()) == 102
    assert val["target_week"].nunique() == 83


# E. one feature list
def test_feature_list_is_the_same_everywhere():
    meta = json.loads((ARTIFACTS / "model_metadata.json").read_text())
    assert meta["feature_names"] == FEATS == list(inference.MODEL_FEATURES)
    assert meta["feature_count"] == len(FEATS) == 11
    with np.load(ARTIFACTS / "preprocessing.npz") as d:
        assert d["mean"].shape == d["std"].shape == (len(FEATS),)
