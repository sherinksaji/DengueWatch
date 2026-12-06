"""
app.py - DengueWatch dashboard (Streamlit front end).

What it does, in one line: ask the API "which areas might become new
dengue hotspots next week?" and show the answer as a Top-5 alert list
and a ranked chart.

Run it from the repository root with:   streamlit run front-end/app.py
It opens in your browser at http://localhost:8501

The DengueWatch API (api/main.py) must be running first, locally or in
Docker, at http://127.0.0.1:8000 - or set DENGUEWATCH_API_URL to its
/predict address.
"""
import datetime as dt
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

# ---------- 1. Settings ----------
# Where the DengueWatch API lives. Override with the DENGUEWATCH_API_URL
# environment variable, e.g. when the API runs on AWS or in another container.
DEFAULT_API = os.environ.get("DENGUEWATCH_API_URL", "http://127.0.0.1:8000/predict")
FIRST_WEEK = dt.date(2020, 3, 23)  # first week the real API answers
LAST_WEEK = dt.date(2020, 7, 13)   # last week the real API answers
MONDAYS = [FIRST_WEEK + dt.timedelta(weeks=i)
           for i in range((LAST_WEEK - FIRST_WEEK).days // 7 + 1)]

st.set_page_config(page_title="DengueWatch", page_icon="🦟", layout="wide")


# ---------- 2. Ask the API (the "order window") ----------
@st.cache_data(ttl=600, show_spinner="Asking the model...")
def get_forecast(api_url: str, target_week: str) -> dict:
    """Send one week to the API and return its JSON answer."""
    reply = requests.get(api_url, params={"target_week": target_week}, timeout=30)
    reply.raise_for_status()   # turns an error reply into a Python error
    return reply.json()


# ---------- 3. Sidebar: the user's choices ----------
with st.sidebar:
    st.header("Settings")
    target = st.selectbox(
        "Forecast for the week starting (Monday)",
        MONDAYS,
        index=0,
        format_func=lambda d: d.strftime("%a %d %b %Y"),
    )
    api_url = st.text_input("API address", DEFAULT_API)
    st.caption("The API only knows Mondays from 23 Mar to 13 Jul 2020.")

# ---------- 4. Get the forecast, with friendly errors ----------
try:
    data = get_forecast(api_url, target.isoformat())
except requests.ConnectionError:
    st.error(
        f"Can't reach the API at {api_url}.\n\n"
        "Is it running? Start Docker Desktop and run "
        "`docker run --rm -p 8000:8000 denguewatch-api:latest`, "
        "or for practice run `python mock_api.py`."
    )
    st.stop()
except requests.HTTPError as err:
    st.error(f"The API said no ({err.response.status_code}): {err.response.text[:300]}")
    st.stop()

preds = pd.DataFrame(data["predictions"])
alerts = pd.DataFrame(data["alerts"])

# ---------- 5. Headline ----------
st.title("🦟 DengueWatch")
st.write(
    "Which **calm** planning areas (no hotspot in the past 3 weeks) are most "
    "likely to become a **new dengue hotspot** next week? "
    "A hotspot means 3 or more dengue case locations in one week."
)

top = preds.loc[preds["predicted_probability"].idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast week", data["target_week"])
c2.metric("Based on data up to", data["observation_week"])
c3.metric("Areas checked", len(preds))
c4.metric("Highest risk", f"{top['planning_area'].title()} ({top['predicted_probability']:.0%})")

# ---------- 6. Top-5 alerts and the full ranking ----------
left, right = st.columns([2, 3])

with left:
    st.subheader("Top 5 alerts")
    show = alerts.assign(
        Area=alerts["planning_area"].str.title(),
        Chance=alerts["predicted_probability"].map("{:.1%}".format),
    )[["alert_rank", "Area", "Chance"]].rename(columns={"alert_rank": "Rank"})
    st.dataframe(show, hide_index=True)
    st.caption("Ranked by predicted probability only. "
               "Elderly-weighted ranking: waiting on the team's decision.")

with right:
    st.subheader("Every eligible area, ranked")
    chart_df = preds.assign(
        Area=preds["planning_area"].str.title(),
        Alert=preds["planning_area"].isin(alerts["planning_area"])
              .map({True: "Top 5", False: "Other"}),
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("predicted_probability:Q", title="Chance of becoming a new hotspot",
                    axis=alt.Axis(format="%")),
            y=alt.Y("Area:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            color=alt.Color("Alert:N", scale=alt.Scale(domain=["Top 5", "Other"],
                                                       range=["#c0392b", "#9aa5ab"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Area", alt.Tooltip("predicted_probability:Q", format=".1%", title="Chance")],
        )
        .properties(height=max(240, 32 * len(chart_df)))
    )
    st.altair_chart(chart)
