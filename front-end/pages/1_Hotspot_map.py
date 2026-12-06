"""
Hotspot map page - DengueWatch dashboard.

Shows Jenny's interactive map (data_engineering/geo_pipeline.py,
interactive_map) for one week: every residential planning area is coloured
by its number of dengue case locations, and hovering shows the area's
numbers. A hotspot means 3 or more case locations in one week.

Streamlit lists this page in the sidebar automatically when you run
    streamlit run front-end/app.py
from the repository root. It reads files in the repo; no API needed.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[2]   # the repository folder
sys.path.insert(0, str(ROOT))                # so Jenny's code can be imported

from data_engineering.geo_pipeline import (  # noqa: E402  (import after path set)
    interactive_map,
    load_planning_areas,
    residential_only,
)

BOUNDARIES = ROOT / "data" / "raw" / "planning_areas.geojson"
AREA_WEEK = ROOT / "data" / "area_week_2020.csv"

st.set_page_config(page_title="DengueWatch - Hotspot map", page_icon="🗺️", layout="wide")


# ---------- 1. Load the data once ----------
@st.cache_resource(show_spinner="Loading planning-area outlines...")
def get_areas():
    """Residential planning-area outlines, using Jenny's loader."""
    return residential_only(load_planning_areas(BOUNDARIES))


@st.cache_data
def get_table() -> pd.DataFrame:
    """Case locations per planning area per week (2020)."""
    return pd.read_csv(AREA_WEEK, parse_dates=["week_start"])


@st.cache_data(show_spinner="Drawing the map...")
def map_html(week: str) -> str:
    """Run Jenny's interactive_map for one week and return the page it draws."""
    with tempfile.TemporaryDirectory() as tmp:
        m = interactive_map(get_areas(), get_table(), week, Path(tmp) / "map.html")
    return m.get_root().render()


try:
    table = get_table()
    get_areas()
except FileNotFoundError as err:
    st.error(f"A data file is missing: {err}. Run the dashboard from the repository folder.")
    st.stop()

weeks = sorted(table["week_start"].dt.date.unique())

# ---------- 2. Sidebar ----------
with st.sidebar:
    st.header("Settings")
    week = st.selectbox(
        "Week starting (Monday)",
        weeks,
        index=len(weeks) - 1,
        format_func=lambda d: d.strftime("%a %d %b %Y"),
    )
    st.caption(f"Weeks available: {weeks[0]:%d %b} to {weeks[-1]:%d %b %Y}.")

this_week = table[table["week_start"].dt.date == week]

# ---------- 3. Headline ----------
st.title("🗺️ Hotspot map")
st.write(
    "Dengue **case locations** in each residential planning area for one week. "
    "Darker areas had more. Hover over an area to see its numbers. "
    "A **hotspot** means 3 or more case locations in one week."
)

busiest = this_week.loc[this_week["n_localities"].idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Week", f"{week:%d %b %Y}")
c2.metric("Hotspots", f"{int(this_week['hotspot'].sum())} of {len(this_week)} areas")
c3.metric("Case locations", f"{int(this_week['n_localities'].sum()):,}")
c4.metric("Busiest area", f"{busiest['planning_area'].title()} ({int(busiest['n_localities'])})")

# ---------- 4. Map and hotspot list ----------
left, right = st.columns([3, 1])
with left:
    if hasattr(st, "iframe"):   # newer Streamlit
        st.iframe(map_html(week.isoformat()), height=560)
    else:                       # older Streamlit
        components.html(map_html(week.isoformat()), height=560)
with right:
    st.subheader("Hotspot areas")
    hot = (this_week[this_week["hotspot"] == 1]
           .sort_values(["n_localities", "planning_area"], ascending=[False, True]))
    st.dataframe(
        pd.DataFrame({"Area": hot["planning_area"].str.title(),
                      "Case locations": hot["n_localities"].astype(int)}),
        hide_index=True,
    )

st.caption("Map: Jenny's `interactive_map` (data_engineering/geo_pipeline.py). "
           "Data: NEA dengue clusters archived by SGCharts; boundaries: URA Master Plan 2019.")
