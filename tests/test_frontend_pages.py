"""
Tests for the two extra dashboard pages:
  front-end/pages/1_Hotspot_map.py    (Jenny's interactive map)
  front-end/pages/2_Fairness_audit.py (Shirley's bias audit)

Both pages read files in the repository, so no API or internet is needed.
Expected numbers are worked out here from the data files directly, or taken
from Shirley's README (fairness/README_MODEL_AUDIT.md).
"""
import datetime as dt
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MAP_PAGE = str(ROOT / "front-end" / "pages" / "1_Hotspot_map.py")
AUDIT_PAGE = str(ROOT / "front-end" / "pages" / "2_Fairness_audit.py")
AREA_WEEK_2020 = ROOT / "data" / "area_week_2020.csv"


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    """The pages cache their results; start every test fresh."""
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def run_page(path):
    return AppTest.from_file(path, default_timeout=120).run()


def week_rows(week):
    table = pd.read_csv(AREA_WEEK_2020, parse_dates=["week_start"])
    return table[table["week_start"].dt.date == week]


# ---------- Hotspot map ----------

def test_map_page_offers_every_week_and_starts_on_the_latest():
    at = run_page(MAP_PAGE)

    assert not at.exception
    assert not at.error
    weeks = pd.read_csv(AREA_WEEK_2020)["week_start"].nunique()
    picker = at.sidebar.selectbox[0]
    assert len(picker.options) == weeks
    assert picker.value == dt.date(2020, 7, 6)


def test_map_page_numbers_match_the_data():
    week = dt.date(2020, 3, 23)
    at = run_page(MAP_PAGE)
    at.sidebar.selectbox[0].set_value(week).run()

    rows = week_rows(week)
    busiest = rows.loc[rows["n_localities"].idxmax()]
    metrics = {m.label: m.value for m in at.metric}
    assert not at.exception
    assert metrics["Week"] == "23 Mar 2020"
    assert metrics["Hotspots"] == f"{int(rows['hotspot'].sum())} of {len(rows)} areas"
    assert metrics["Case locations"] == f"{int(rows['n_localities'].sum()):,}"
    assert metrics["Busiest area"] == (
        f"{busiest['planning_area'].title()} ({int(busiest['n_localities'])})")


def test_hotspot_list_shows_only_hotspots_busiest_first():
    week = dt.date(2020, 5, 4)
    at = run_page(MAP_PAGE)
    at.sidebar.selectbox[0].set_value(week).run()

    shown = at.dataframe[0].value
    rows = week_rows(week)
    hot = rows[rows["hotspot"] == 1]
    assert len(shown) == len(hot)
    assert set(shown["Area"]) == set(hot["planning_area"].str.title())
    assert (shown["Case locations"].min()) >= 3          # hotspot = 3+ locations
    assert list(shown["Case locations"]) == sorted(shown["Case locations"], reverse=True)


def test_map_is_drawn_with_every_area():
    at = run_page(MAP_PAGE)

    maps = at.get("iframe")
    assert len(maps) == 1
    page = maps[0].proto.srcdoc
    assert "leaflet" in page.lower()                     # it is a real web map
    for area in week_rows(dt.date(2020, 7, 6))["planning_area"]:
        assert area in page                              # every area can be hovered


# ---------- Fairness audit ----------

def test_audit_headline_matches_shirleys_results():
    at = run_page(AUDIT_PAGE)

    assert not at.exception
    assert not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["New hotspots"] == "102"
    assert metrics["Model caught"] == "64 (62.7%)"
    assert metrics["Last-week rule caught"] == "58 (56.9%)"
    assert metrics["Both missed"] == "28"


def test_audit_can_compare_by_each_group_type():
    at = run_page(AUDIT_PAGE)
    picker = at.sidebar.selectbox[0]
    assert picker.options == ["URA region", "Historical dengue burden", "Estate group"]

    expected = {
        "URA region": ["Central", "East", "North", "North-East", "West"],
        "Historical dengue burden": ["Low", "Medium", "High"],
        "Estate group": ["Mature", "Non-mature", "Mainly private"],
    }
    for dimension, groups in expected.items():
        at.sidebar.selectbox[0].set_value(dimension).run()
        assert not at.exception
        assert list(at.dataframe[0].value["Group"]) == groups


def test_audit_flags_weak_and_small_groups():
    at = run_page(AUDIT_PAGE)   # starts on URA region

    table = at.dataframe[0].value.set_index("Group")
    assert "10+ pts below overall" in table.loc["North-East", "Note"]
    assert "Too few to judge" in table.loc["East", "Note"]
    assert table.loc["Central", "Note"] == "-"


def test_audit_problem_is_shown_to_the_user():
    from fairness import bias_audit

    with patch.object(bias_audit, "run", side_effect=bias_audit.AuditError("bad input")):
        at = run_page(AUDIT_PAGE)

    assert not at.exception
    assert len(at.error) == 1
    assert "bad input" in at.error[0].value
    assert len(at.metric) == 0
