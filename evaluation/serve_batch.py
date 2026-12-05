"""
DengueWatch weekly batch forecast: how the trained model is used in practice.

Each Monday, once NEA's latest cluster list is in the area x week table, run

  python serve_batch.py --model artifacts --areas data/raw/planning_areas.geojson

It forecasts the week AFTER the latest week in the table and writes (default results/forecast/):
  forecast_<target week>.csv   every residential area: risk, alert yes/no, rank, this week's case
                               locations, and why an area was not scored
  forecast_<target week>.png   map of the risks, alerted areas outlined
  monitoring_log.csv           one row per run: run time, areas scored / not scored, alerts, feature
                               drift (PSI) against the training years, and the realised precision /
                               recall of earlier forecasts whose week has now been observed

The model (--model)
  - Member 2's frozen model: the `artifacts` folder (model_metadata.json, preprocessing.npz,
    tuned_random_forest.pkl), with his inference.py and models.py in the code folder. Predictions and
    the weekly alert list come from HIS predict() and rank_weekly_alerts(), unchanged: only areas with
    no hotspot in the last 3 weeks are scored, and the top `weekly_alert_budget` (5) are alerted.
  - Or a single file saved with save_model() below.
  - Omitted: the "same as last week" baseline, so the pipeline runs before any model exists.

Monitoring (what to watch if this were deployed)
  - Data freshness: the latest week in the table should be last week; a gap week means no forecast.
  - Feature drift: PSI per feature over the last 4 weeks vs the training years (2014-2017).
    PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 drifted -> investigate or retrain.
  - Realised performance: precision / recall of past alerts once their week is observed.
  - Run time: seconds per run.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data_engineering.features as fx
from modelling.metrics import precision_recall_f1

PSI_WATCH, PSI_DRIFT = 0.10, 0.25
TRAIN_YEARS = (2014, 2017)
SEASONAL = {
    "week_sin",
    "week_cos",
    "month",
}  # a 4-week window always differs from a whole year: not drift


# ---------------------------------------------------------------- model
def reference_from_matrix(X, features) -> dict:
    """Bin edges and shares of each training feature, for the drift check."""
    X = np.asarray(X, float)
    reference = {}
    for j, f in enumerate(features):
        col = X[:, j][~np.isnan(X[:, j])]
        if len(col) == 0:
            continue
        values = np.unique(col)
        if len(values) <= 10:  # few distinct values (e.g. 0/1 flags): one bin per value
            edges = np.r_[
                values[0] - 0.5, (values[:-1] + values[1:]) / 2, values[-1] + 0.5
            ]
        else:  # otherwise deciles of the training data
            edges = np.unique(np.quantile(col, np.linspace(0, 1, 11)))
        reference[f] = {"edges": edges, "share": _bin_shares(col, edges)}
    return reference


def save_model(
    path,
    model,
    features,
    X_train,
    scaler=None,
    rule="threshold",
    threshold=0.5,
    name="",
    trained_on="",
    notes="",
) -> Path:
    """Save a model as one file. X_train: training features BEFORE scaling (only a summary is kept).
    rule: 'threshold' (flag when prob >= threshold) or 'mean+sd' (Huang et al.'s weekly rule).
    """
    artifact = {
        "model": model,
        "scaler": scaler,
        "features": list(features),
        "rule": rule,
        "threshold": threshold,
        "reference": reference_from_matrix(X_train, features),
        "name": name or type(model).__name__,
        "trained_on": trained_on,
        "notes": notes,
        "saved": datetime.now().isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(artifact, fh)
    print(f"Saved model to {path}")
    return path


def load_model(path) -> dict:
    """Only load model files your own team made: pickle can run code when it loads."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


def training_rows(t: pd.DataFrame, features, eligible_only: bool) -> pd.DataFrame:
    """The rows the model was trained on: target weeks in the training years, all features present."""
    rows = t[t["target_week"].dt.year.between(*TRAIN_YEARS) & t["y_next"].notna()]
    if eligible_only:
        rows = rows[rows["new_eligible"]]
    return rows.dropna(subset=list(features))


def load_artifact(path, t: pd.DataFrame | None = None) -> dict:
    """Load Member 2's artifacts folder, or a single save_model() file. Returns a dict with
    name, features, rule, budget, eligible_only, predict(df) -> probabilities, reference.
    """
    p = Path(path)
    if p.is_dir() or p.name == "model_metadata.json":
        folder = p if p.is_dir() else p.parent
        try:
            from modelling import (
                inference,
            )  # Member 2's inference.py (needs his models.py for the pickle)
        except ImportError as e:
            raise SystemExit(
                "Put Member 2's inference.py and models.py in the code folder "
                f"(next to serve_batch.py): {e}"
            )
        meta = json.loads((folder / "model_metadata.json").read_text())
        art = {
            "kind": "frozen",
            "name": meta.get("model_name", "frozen model"),
            "features": meta["feature_names"],
            "rule": "budget",
            "budget": int(meta.get("weekly_alert_budget", 5)),
            "eligible_only": True,
            "trained_on": meta.get("training_period", ""),
            "test_status": meta.get("test_status", ""),
            "validation_pr_auc": meta.get("validation_pr_auc"),
            "saved": meta.get("model_selection_status", ""),
            "predict": lambda df: inference.predict(df, folder),
            "rank": lambda df, budget: inference.rank_weekly_alerts(df, budget=budget),
        }
    else:
        art = load_model(p)
        model, scaler, feats = art["model"], art.get("scaler"), art["features"]

        def predict(df):
            X = df[feats].to_numpy(float)
            return np.asarray(
                model.predict_proba(scaler.transform(X) if scaler is not None else X)
            ).reshape(-1)

        art.update(
            kind="file",
            predict=predict,
            budget=art.get("budget"),
            eligible_only=art.get("eligible_only", False),
        )
    if not art.get("reference") and t is not None:
        tr = training_rows(t, art["features"], art["eligible_only"])
        art["reference"] = reference_from_matrix(
            tr[art["features"]].to_numpy(float), art["features"]
        )
    return art


def baseline_artifact(budget: int | None = None) -> dict | None:
    """Baselines to compare against. With a budget: 'any case last week', i.e. the new-eligible areas
    with the most case locations this week, top `budget` (ties alphabetical, like the model).
    """
    if budget is None:
        return None  # "same as last week", all areas
    return {
        "kind": "baseline",
        "name": f"Baseline: any case last week (top {budget} new)",
        "features": ["n_localities"],
        "rule": "budget",
        "budget": budget,
        "eligible_only": True,
        "predict": lambda df: np.minimum(df["n_localities"].to_numpy(float) / 3, 1.0),
        "reference": {},
    }


# ---------------------------------------------------------------- drift
def _bin_shares(values, edges) -> np.ndarray:
    """Share of values in each bin defined by edges (outer bins open-ended)."""
    inner = edges[1:-1]
    idx = np.searchsorted(inner, values, side="right")
    return np.bincount(idx, minlength=len(inner) + 1) / max(len(values), 1)


def psi(reference: dict, values) -> float:
    """Population stability index: sum over bins of (now - train) * ln(now / train)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    expected = np.clip(reference["share"], 1e-4, None)
    actual = np.clip(_bin_shares(v, reference["edges"]), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


# ---------------------------------------------------------------- forecast
def _select_budget(scored: pd.DataFrame, budget: int) -> set:
    """Top `budget` by probability, ties broken alphabetically (same policy as rank_weekly_alerts)."""
    s = scored.sort_values(
        ["prob", "planning_area"], ascending=[False, True], kind="mergesort"
    )
    return set(s["planning_area"].head(budget))


def forecast(
    t: pd.DataFrame, artifact: dict | None, week=None
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Score every area for the week after `week` (default: the latest week in the table)."""
    week = pd.Timestamp(week) if week is not None else t["week_start"].max()
    now = t[t["week_start"] == week].copy()
    if now.empty:
        raise SystemExit(f"No rows for week {week:%Y-%m-%d} in the table.")
    if now["n_localities"].isna().all():
        raise SystemExit(
            f"Week {week:%Y-%m-%d} has no snapshot (gap week): no forecast can be made."
        )
    now["target_week"] = week + pd.Timedelta(days=7)
    eligible = now["new_eligible"] == True  # noqa: E712
    now["prob"] = np.nan

    if artifact is None:  # baseline: same as last week
        ok = now["hot"].notna()
        now.loc[ok, "prob"] = now.loc[ok, "hot"]
        now["flag"] = ok & (now["prob"] >= 0.5)
    else:
        feats = artifact["features"]
        missing_cols = [f for f in feats if f not in now.columns]
        if missing_cols:
            raise SystemExit(
                f"The model needs features this table cannot provide: {missing_cols}. "
                "Pass --areas for the spatial features."
            )
        ok = now[feats].notna().all(axis=1) & np.isfinite(now[feats].astype(float)).all(
            axis=1
        )
        if artifact.get("eligible_only"):
            ok &= eligible
        if ok.any():
            now.loc[ok, "prob"] = artifact["predict"](now.loc[ok])
        rule = artifact.get("rule", "threshold")
        if rule == "budget":
            scored = now.loc[
                ok, ["planning_area", "target_week", "new_eligible", "prob"]
            ]
            if "rank" in artifact and len(scored):
                alerts = artifact["rank"](
                    scored.rename(columns={"prob": "predicted_probability"}).astype(
                        {"new_eligible": bool}
                    ),
                    artifact["budget"],
                )
                chosen = set(alerts["planning_area"])
            else:
                chosen = _select_budget(scored, artifact["budget"])
            now["flag"] = now["planning_area"].isin(chosen)
        elif rule == "mean+sd":
            p = now.loc[ok, "prob"]
            now["flag"] = ok & (now["prob"] > p.mean() + p.std(ddof=1))
        else:
            now["flag"] = ok & (now["prob"] >= artifact.get("threshold", 0.5))

    scored = now["prob"].notna()
    already_hot = artifact is not None and artifact.get("eligible_only")
    now["status"] = np.select(
        [scored, bool(already_hot) & now["hot_last3"].notna() & ~eligible],
        ["scored", "not scored: hotspot in the last 3 weeks (already known)"],
        "not scored: missing history (gap week)",
    )
    now["rank"] = now["prob"].rank(ascending=False, method="first")
    cols = [
        "rank",
        "planning_area",
        "prob",
        "flag",
        "n_localities",
        "hot",
        "new_eligible",
        "nearest_hot_km",
        "hot_neighbours",
        "target_week",
        "status",
    ]
    out = (
        now.reindex(columns=cols)
        .rename(
            columns={
                "n_localities": "case_locations_this_week",
                "hot": "hotspot_this_week",
                "new_eligible": "would_be_new_hotspot",
            }
        )
        .sort_values(["rank", "planning_area"], na_position="last")
        .reset_index(drop=True)
    )
    return out, week


def drift_report(
    t: pd.DataFrame, artifact: dict | None, week, n_weeks: int = 4
) -> dict:
    """PSI per feature over the last n_weeks vs the training years (one week of 35 areas is too few)."""
    if artifact is None or not artifact.get("reference"):
        return {}
    recent = t[
        (t["week_start"] <= week)
        & (t["week_start"] > week - pd.Timedelta(weeks=n_weeks))
    ]
    if artifact.get("eligible_only"):
        recent = recent[
            recent["new_eligible"] == True
        ]  # noqa: E712  same rows as training
    return {
        f"psi_{f}": round(psi(ref, recent[f]), 3)
        for f, ref in artifact["reference"].items()
        if f in recent.columns and f not in SEASONAL
    }


def check_past_forecasts(out_dir: Path, t: pd.DataFrame) -> dict:
    """Realised precision / recall of every earlier forecast whose target week is now observed."""
    actual = t[["planning_area", "week_start", "hot"]].rename(
        columns={"week_start": "target_week", "hot": "actual"}
    )
    frames = []
    for f in sorted(out_dir.glob("forecast_*.csv")):
        p = pd.read_csv(f, parse_dates=["target_week"])
        frames.append(
            p[p["status"] == "scored"][["planning_area", "target_week", "flag"]]
        )
    if not frames:
        return {}
    past = (
        pd.concat(frames)
        .merge(actual, on=["planning_area", "target_week"])
        .dropna(subset=["actual"])
    )
    if past.empty:
        return {}
    prec, rec, f1 = precision_recall_f1(past["actual"] == 1, past["flag"].astype(bool))
    return {
        "past_weeks_checked": past["target_week"].nunique(),
        "past_flags": int(past["flag"].sum()),
        "past_hotspots": int((past["actual"] == 1).sum()),
        "past_precision": (
            round(prec, 3) if past["flag"].any() else np.nan
        ),  # undefined with no flags
        "past_recall": (
            round(rec, 3) if (past["actual"] == 1).any() else np.nan
        ),  # undefined with no hotspots
        "past_f1": round(f1, 3),
    }


def forecast_map(areas, fc: pd.DataFrame, out_png, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    data = areas.merge(fc, on="planning_area", how="left")
    ramp = ListedColormap(
        ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    )
    fig, ax = plt.subplots(figsize=(11, 6.5))
    data.plot(ax=ax, color="#eeeeea", edgecolor="#c3c2b7", linewidth=0.4)
    have = data.dropna(subset=["prob"])
    have.plot(
        column="prob",
        cmap=ramp,
        vmin=0,
        vmax=1,
        ax=ax,
        edgecolor="#fcfcfb",
        linewidth=0.6,
        legend=True,
        legend_kwds={"label": "forecast risk of a hotspot next week", "shrink": 0.6},
    )
    flagged = have[have["flag"] == True]  # noqa: E712 (column may hold numpy bools)
    if len(flagged):
        flagged.boundary.plot(ax=ax, color="#0b0b0b", linewidth=1.8)
    for _, r in flagged.iterrows():
        pt = r.geometry.representative_point()
        ax.annotate(
            r["planning_area"].title(),
            (pt.x, pt.y),
            fontsize=7.5,
            ha="center",
            color="#0b0b0b",
            bbox={
                "boxstyle": "round,pad=0.2",
                "fc": "#fcfcfb",
                "ec": "none",
                "alpha": 0.85,
            },
        )
    ax.set_axis_off()
    ax.set_title(title, fontsize=12)
    fig.text(
        0.01,
        0.01,
        "Bold outline: alerted for inspection. Grey: not scored (already a hotspot, gap week) or non-residential. "
        "Boundaries: URA Master Plan 2019.",
        fontsize=7.5,
        color="#52514e",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(
    tables,
    model_path=None,
    areas_path=None,
    week=None,
    out="results/forecast",
    threshold_hot=3,
):
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = fx.load_table(tables)
    areas = None
    if areas_path:
        import geo_pipeline as gp

        areas = gp.residential_only(gp.load_planning_areas(areas_path))
        table = table[table["planning_area"].isin(set(areas["planning_area"]))]
    t = fx.build_features(table, areas, threshold_hot)
    artifact = load_artifact(model_path, t) if model_path else None

    fc, week = forecast(t, artifact, week)
    target = fc["target_week"].iloc[0]
    name = artifact["name"] if artifact else "baseline: same as last week"
    csv = out / f"forecast_{target:%Y-%m-%d}.csv"
    past = check_past_forecasts(out, t)  # before writing this week's file
    fc.round({"prob": 4, "nearest_hot_km": 2}).to_csv(csv, index=False)
    if areas is not None:
        forecast_map(
            areas,
            fc,
            out / f"forecast_{target:%Y-%m-%d}.png",
            f"Dengue hotspot forecast for the week of {target:%d %b %Y} ({name})",
        )

    log = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": name,
        "data_week": f"{week:%Y-%m-%d}",
        "forecast_week": f"{target:%Y-%m-%d}",
        "areas_scored": int((fc["status"] == "scored").sum()),
        "areas_not_scored": int((fc["status"] != "scored").sum()),
        "areas_flagged": int(fc["flag"].sum()),
        "new_hotspots_flagged": int(
            (fc["flag"] & (fc["would_be_new_hotspot"] == True)).sum()
        ),  # noqa: E712
        "mean_prob": round(float(fc["prob"].mean()), 3),
        **drift_report(t, artifact, week),
        **past,
        "run_seconds": round(time.perf_counter() - start, 2),
    }
    drifted = [k[4:] for k, v in log.items() if k.startswith("psi_") and v > PSI_DRIFT]
    log["drift_alert"] = ", ".join(drifted)
    log_path = out / "monitoring_log.csv"
    old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([log])], ignore_index=True).to_csv(
        log_path, index=False
    )  # columns may grow

    print(
        f"Forecast for week of {target:%d %b %Y} using data up to {week:%d %b %Y} ({name})"
    )
    show = fc[fc["status"] == "scored"].head(10)[
        [
            "rank",
            "planning_area",
            "prob",
            "flag",
            "case_locations_this_week",
            "would_be_new_hotspot",
        ]
    ]
    print(show.to_string(index=False, float_format="{:.2f}".format))
    print(
        f"\n{log['areas_flagged']} areas flagged, {log['areas_not_scored']} not scored, "
        f"run time {log['run_seconds']} s"
    )
    if drifted:
        print(f"DRIFT ALERT (PSI > {PSI_DRIFT}): {log['drift_alert']}")
    if past:
        print(
            f"Earlier forecasts, now observed ({past['past_weeks_checked']} weeks, {past['past_flags']} flags, "
            f"{past['past_hotspots']} hotspots): precision {past['past_precision']}, recall {past['past_recall']}"
        )
    print(f"Saved {csv} and appended {log_path}")
    return fc, log


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--table",
        nargs="+",
        default=["data/area_week_sgcharts.csv", "data/area_week_2020.csv"],
    )
    ap.add_argument(
        "--model",
        help="Member 2's artifacts folder, or a save_model() file; omit for the baseline",
    )
    ap.add_argument(
        "--areas", help="planning-area GeoJSON (spatial features and the map)"
    )
    ap.add_argument(
        "--week", help="forecast from this week (YYYY-MM-DD, a Monday); default: latest"
    )
    ap.add_argument("--out", default="results/forecast")
    args, _ = ap.parse_known_args()  # ignores Jupyter's '-f' argument under %run
    run(args.table, args.model, args.areas, args.week, args.out)


if __name__ == "__main__":
    main()
