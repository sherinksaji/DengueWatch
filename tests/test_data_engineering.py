"""Layer 1: data validation.

Checks the input tables before anything is built on them, so a bad or changed
file fails CI here, with a clear message, instead of silently shifting results.

Run:  python -m pytest -q tests/test_data.py
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from data_engineering import simple_forecasts as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# The two area-week tables (same columns; the 2020 file refreshes part of 2020).
AREA_WEEK_TABLES = {
    "sgcharts": ROOT / "data" / "area_week_sgcharts.csv",
    "2020": ROOT / "data" / "area_week_2020.csv",
}
REQUIRED_COLUMNS = ["planning_area", "week_start", "n_localities", "hotspot"]

N_AREAS = 35  # residential planning areas in the study
HOTSPOT_THRESHOLD = 3  # hotspot = 3+ case localities
MAX_LOCALITIES = 1000  # sanity cap; the real maximum is 329
MAX_GAP_WEEKS = 12  # longest run of missing weekly snapshots (actual: 11)
REGIONS = {"Central", "East", "North", "North-East", "West"}
ESTATE_GROUPS = {"mature", "non-mature", "mainly private"}

# Minimum weeks per split, to catch a truncated file (actual: 168 / 96 / 26).
SPLIT_MIN_WEEKS = {(2014, 2017): 150, (2018, 2019): 90, (2020, 2020): 20}


# fixtures
@pytest.fixture(scope="module", params=list(AREA_WEEK_TABLES))
def table(request):
    path = AREA_WEEK_TABLES[request.param]
    assert path.exists(), f"missing input table: {path.name}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def main_table():
    return pd.read_csv(AREA_WEEK_TABLES["sgcharts"])


@pytest.fixture(scope="module")
def regions():
    return pd.read_csv(DATA / "regions.csv")


@pytest.fixture(scope="module")
def estates():
    return pd.read_csv(DATA / "estate_groups.csv")


@pytest.fixture(scope="module")
def geo_areas():
    with open(DATA / "raw" / "planning_areas.geojson") as f:
        g = json.load(f)
    return {
        ft["properties"]["PLN_AREA_N"]: ft["properties"]["REGION_N"]
        for ft in g["features"]
    }


# area-week tables: both files
def test_schema(table):
    missing = set(REQUIRED_COLUMNS) - set(table.columns)
    assert not missing, f"missing columns: {missing}"
    assert pd.api.types.is_integer_dtype(
        table["n_localities"]
    ), "n_localities must be integers"
    assert pd.api.types.is_integer_dtype(
        table["hotspot"]
    ), "hotspot must be 0/1 integers"


def test_no_missing_values(table):
    nulls = table[REQUIRED_COLUMNS].isna().sum()
    assert nulls.sum() == 0, f"missing values:\n{nulls[nulls > 0]}"


def test_planning_area_names_are_clean(table):
    names = table["planning_area"]
    assert (
        names == names.str.strip().str.upper()
    ).all(), "names must be upper case with no extra spaces"


def test_exactly_35_areas(table):
    assert table["planning_area"].nunique() == N_AREAS


def test_one_row_per_area_week(table):
    dups = table.duplicated(["planning_area", "week_start"])
    assert not dups.any(), f"{dups.sum()} duplicate area-week rows"


def test_balanced_panel(table):
    """Every area has the same set of weeks (missing snapshots are missing for all areas)."""
    weeks_per_area = table.groupby("planning_area")["week_start"].apply(frozenset)
    assert weeks_per_area.nunique() == 1, "areas cover different weeks"


def test_weeks_are_mondays(table):
    weeks = pd.to_datetime(table["week_start"], format="%Y-%m-%d")
    bad = table.loc[weeks.dt.dayofweek != 0, "week_start"].unique()
    assert len(bad) == 0, f"week_start must be a Monday: {bad[:5]}"


def test_counts_in_range(table):
    n = table["n_localities"]
    assert (n >= 0).all(), "negative locality counts"
    assert (n <= MAX_LOCALITIES).all(), f"implausible count: {n.max()}"


def test_hotspot_matches_threshold(table):
    expected = (table["n_localities"] >= HOTSPOT_THRESHOLD).astype(int)
    wrong = table[table["hotspot"] != expected]
    assert wrong.empty, f"{len(wrong)} rows where hotspot != (n_localities >= 3)"


# main table: coverage
def test_date_range(main_table):
    weeks = pd.to_datetime(main_table["week_start"])
    assert weeks.min() <= pd.Timestamp(
        "2014-01-06"
    ), "training years must start by early 2014"
    assert weeks.max() >= pd.Timestamp("2020-07-06"), "2020 test weeks are missing"


def test_enough_weeks_per_split(main_table):
    years = pd.to_datetime(main_table["week_start"].drop_duplicates()).dt.year
    for (y0, y1), minimum in SPLIT_MIN_WEEKS.items():
        n = years.between(y0, y1).sum()
        assert n >= minimum, f"{y0}-{y1}: only {n} weeks (expected at least {minimum})"


def test_gaps_are_bounded(main_table):
    weeks = pd.to_datetime(main_table["week_start"].drop_duplicates()).sort_values()
    gaps = weeks.diff().dt.days.dropna() / 7
    assert (gaps == gaps.round()).all(), "weeks must be whole weeks apart"
    assert gaps.max() <= MAX_GAP_WEEKS, f"gap of {gaps.max():.0f} weeks in the data"


def test_every_week_has_some_activity_overall(main_table):
    """Catches a file where all counts were zeroed out by a failed geocode."""
    assert main_table["n_localities"].sum() > 0
    assert main_table.groupby("week_start")["n_localities"].sum().gt(0).mean() > 0.9


def test_missing_weeks_stay_missing_not_zero(main_table):
    """A week with no snapshot must be NaN after completion, never a quiet zero."""
    full = sf.complete_weeks(main_table, HOTSPOT_THRESHOLD)
    observed = set(pd.to_datetime(main_table["week_start"]))
    gap_rows = full[~full["week_start"].isin(observed)]
    assert len(gap_rows) > 0, "expected some missing weeks in the history"
    assert gap_rows["n_localities"].isna().all()
    assert gap_rows["hot"].isna().all()


def test_2020_tables_agree_where_they_overlap():
    a = pd.read_csv(AREA_WEEK_TABLES["sgcharts"])
    b = pd.read_csv(AREA_WEEK_TABLES["2020"])
    m = a.merge(b, on=["planning_area", "week_start"], suffixes=("_a", "_b"))
    assert len(m) > 0, "the two tables should share some 2020 weeks"
    assert set(a["planning_area"]) == set(b["planning_area"])
    diff = (m["n_localities_a"] - m["n_localities_b"]).abs()
    assert diff.max() <= 1, f"overlapping weeks differ by up to {diff.max()} localities"
    assert (diff > 0).mean() < 0.02, "too many overlapping rows disagree"


# lookup tables
def test_regions_lookup(main_table, regions):
    assert regions["planning_area"].is_unique
    assert (
        set(regions["region"]) <= REGIONS
    ), f"unknown regions: {set(regions['region']) - REGIONS}"
    assert set(regions["planning_area"]) == set(main_table["planning_area"])


def test_estate_lookup(main_table, estates):
    assert estates["planning_area"].is_unique
    assert set(estates["estate_group"]) <= ESTATE_GROUPS
    assert estates["estate_group"].notna().all()
    assert set(estates["planning_area"]) == set(main_table["planning_area"])


def test_boundaries_cover_every_area(main_table, geo_areas):
    missing = set(main_table["planning_area"]) - set(geo_areas)
    assert not missing, f"no boundary for: {missing}"


def test_regions_match_ura_boundaries(regions, geo_areas):
    ura = regions["planning_area"].map(geo_areas).str.replace(" REGION", "").str.title()
    wrong = regions[ura != regions["region"]]
    assert wrong.empty, f"region differs from URA:\n{wrong}"
