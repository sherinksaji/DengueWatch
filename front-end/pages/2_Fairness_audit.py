"""
Fairness audit page - DengueWatch dashboard.

Runs Shirley's bias audit (fairness/bias_audit.py) and her model-versus-
baseline comparison (fairness/compare_model_baseline.py) on the 2018-2019
validation forecasts, then shows how many NEW hotspots the model caught in
each kind of place: URA region, historical dengue burden and estate group.
The baseline is the simple rule "alert the five areas with the most case
locations last week".

Streamlit lists this page in the sidebar automatically when you run
    streamlit run front-end/app.py
from the repository root. It reads files in the repo; no API needed.
"""
import sys
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]   # the repository folder
sys.path.insert(0, str(ROOT))                # so Shirley's code can be imported

from fairness import bias_audit, compare_model_baseline  # noqa: E402

AREA_WEEK = ROOT / "data" / "area_week_sgcharts.csv"
PREDICTIONS = ROOT / "fairness" / "data" / "predictions_val.csv"
GROUPS = ROOT / "fairness" / "data" / "area_groups.csv"

# The same settings Shirley's notebook (fairness/02_bias_audit.ipynb) uses.
AUDIT_ARGS = [
    "model", "--predictions", str(PREDICTIONS),
    "--area-week", str(AREA_WEEK), "--groups", str(GROUPS),
    "--true-col", "y_next", "--score-col", "prob", "--pred-col", "flag",
    "--scope", "all",
    "--history-start", "2014-01-01", "--history-end", "2017-12-25",
    "--eval-start", "2018-01-01", "--eval-end", "2019-12-31",
]

st.set_page_config(page_title="DengueWatch - Fairness audit", page_icon="⚖️", layout="wide")


# ---------- 1. Run Shirley's audit once ----------
@st.cache_data(show_spinner="Running the fairness audit...")
def run_audit() -> pd.DataFrame:
    """Run the audit and the baseline comparison; return Shirley's comparison table."""
    with tempfile.TemporaryDirectory() as tmp:
        args = bias_audit.build_parser().parse_args(AUDIT_ARGS + ["--out", tmp])
        bias_audit.run(args)
        evaluated = pd.read_csv(Path(tmp) / "evaluated_rows.csv", encoding="utf-8-sig")
    history = bias_audit.load_history(AREA_WEEK)
    rows, _ = compare_model_baseline.compute_comparison(evaluated, history)
    return compare_model_baseline.make_table(rows)


try:
    table = run_audit()
except (bias_audit.AuditError, FileNotFoundError, ValueError) as err:
    st.error(f"The fairness audit could not run: {err}")
    st.stop()

overall = table[table["dimension"] == "Overall"].iloc[0]
dimensions = [d for d in table["dimension"].unique() if d != "Overall"]

# ---------- 2. Sidebar ----------
with st.sidebar:
    st.header("Settings")
    dimension = st.selectbox("Compare areas by", dimensions)
    st.caption("Validation period: 2018-2019, 35 residential planning areas.")

# ---------- 3. Headline ----------
st.title("⚖️ Fairness audit")
st.write(
    "Does the model miss **new dengue hotspots** more often in some kinds of places? "
    "*Recall* = the share of new hotspots that got an alert. "
    "The model is compared with a simple rule: alert the five areas with the most "
    "case locations last week."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("New hotspots", int(overall["new_hotspots"]))
c2.metric("Model caught", f"{int(overall['model_caught'])} ({overall['model_recall']:.1%})")
c3.metric("Last-week rule caught",
          f"{int(overall['baseline_caught'])} ({overall['baseline_recall']:.1%})")
c4.metric("Both missed", int(overall["both_missed"]))

# ---------- 4. One group type: table and chart ----------
part = table[table["dimension"] == dimension]


def note(row) -> str:
    notes = []
    if row["more_than_10pp_below_overall"]:
        notes.append("10+ pts below overall")
    if row["fewer_than_20_hotspots"]:
        notes.append("Too few to judge (<20)")
    return "; ".join(notes) or "-"


left, right = st.columns([3, 2])
with left:
    st.subheader(dimension)
    st.dataframe(
        pd.DataFrame({
            "Group": part["group"],
            "Areas": part["planning_areas"].astype(int),
            "New hotspots": part["new_hotspots"].astype(int),
            "Model recall": part["model_recall"].map("{:.1%}".format),
            "Last-week rule recall": part["baseline_recall"].map("{:.1%}".format),
            "Note": part.apply(note, axis=1),
        }),
        hide_index=True,
    )
with right:
    long = part.melt(id_vars="group", value_vars=["model_recall", "baseline_recall"],
                     var_name="Method", value_name="Recall")
    long["Method"] = long["Method"].map({"model_recall": "Model",
                                         "baseline_recall": "Last-week rule"})
    bars = alt.Chart(long).mark_bar().encode(
        x=alt.X("Recall:Q", title="Recall", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("group:N", title=None, sort=list(part["group"])),
        yOffset="Method:N",
        color=alt.Color("Method:N", scale=alt.Scale(domain=["Model", "Last-week rule"],
                                                    range=["#c0392b", "#9aa5ab"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["group", "Method", alt.Tooltip("Recall:Q", format=".1%")],
    )
    line = alt.Chart(pd.DataFrame({"x": [overall["model_recall"]]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=2, color="#f0b429").encode(x=alt.X("x:Q", title="Recall"))
    st.altair_chart((bars + line).properties(height=max(200, 60 * len(part))))
    st.caption("Yellow dashed line: the model's overall recall.")

st.caption("Results describe what happened; they do not prove bias or its cause. "
           "Audit: Shirley's `bias_audit.py` and `compare_model_baseline.py` (fairness/).")
