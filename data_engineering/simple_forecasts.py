"""
DengueWatch: score the three simple forecasts on the validation years.

  1. Same as last week      next week's hotspot status = this week's
  2. Same week last year    = status in the same calendar week one year earlier
  3. Any case last week     predict a hotspot if the area had 1+ case location this week
                            (ranked by this week's count, so PR-AUC is meaningful)

Scored two ways:
  - All area-weeks
  - New hotspots only: areas with no hotspot in the previous 3 weeks
    ("Same as last week" always says "no" here, so it cannot catch them)

Usage (notebook):  %run simple_forecasts.py --table data/area_week_sgcharts.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from modelling.metrics import average_precision, precision_recall_f1

FORECASTS = {
    # name: (yes/no prediction column, ranking score column)
    "Same as last week": ("hot", "hot"),
    "Same week last year": ("hot_last_year", "hot_last_year"),
    "Any case last week": ("any_case", "n_localities"),
}


def complete_weeks(table: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Every area x every week. Weeks with no snapshot stay missing (NaN), never zero."""
    t = table.copy()
    t["week_start"] = pd.to_datetime(t["week_start"])
    weeks = pd.date_range(t["week_start"].min(), t["week_start"].max(), freq="W-MON")
    idx = pd.MultiIndex.from_product([sorted(t["planning_area"].unique()), weeks],
                                     names=["planning_area", "week_start"])
    t = t.set_index(["planning_area", "week_start"])[["n_localities"]].reindex(idx).reset_index()
    t["hot"] = np.where(t["n_localities"].isna(), np.nan, (t["n_localities"] >= threshold).astype(float))
    return t


def add_forecasts(t: pd.DataFrame) -> pd.DataFrame:
    """Target (next week) and the three forecasts, using only data up to week t."""
    t = t.sort_values(["planning_area", "week_start"]).copy()
    g = t.groupby("planning_area")["hot"]
    t["y_next"] = g.shift(-1)                       # what we try to predict
    t["target_week"] = t["week_start"] + pd.Timedelta(days=7)
    t["hot_last_year"] = g.shift(51)                # week t+1 minus 52 weeks = t - 51
    t["any_case"] = np.where(t["n_localities"].isna(), np.nan, (t["n_localities"] >= 1).astype(float))
    # no hotspot in weeks t-2..t (all three weeks must have data)
    t["hot_last3"] = g.transform(lambda s: s.rolling(3, min_periods=3).max())
    t["new_eligible"] = t["hot_last3"] == 0
    return t


def bootstrap_ci(df: pd.DataFrame, score: str, n: int = 500, seed: int = 42) -> tuple[float, float]:
    """95% interval for PR-AUC, resampling whole weeks."""
    rng = np.random.default_rng(seed)
    groups = [d for _, d in df.groupby("target_week")]  # one block of rows per week
    vals = []
    for _ in range(n):
        picks = rng.integers(0, len(groups), size=len(groups))  # resample weeks by position
        sample = pd.concat([groups[i] for i in picks])
        if 0 < sample["y_next"].sum() < len(sample):
            vals.append(average_precision(sample["y_next"], sample[score]))
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def score(t: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Evaluate every forecast on the same rows (paired), for all and for new hotspots."""
    cols = [c for pair in FORECASTS.values() for c in pair]
    base = t[t["target_week"].dt.year.isin(years)].dropna(subset=["y_next", *cols])
    rows = []
    for subset, df in [("All area-weeks", base), ("New hotspots only", base[base["new_eligible"]])]:
        for name, (pred, rank) in FORECASTS.items():
            lo, hi = bootstrap_ci(df, rank)
            prec, rec, f1 = precision_recall_f1(df["y_next"], df[pred])
            rows.append({
                "subset": subset, "forecast": name, "rows": len(df),
                "positives": int(df["y_next"].sum()), "base_rate": df["y_next"].mean(),
                "pr_auc": average_precision(df["y_next"], df[rank]),
                "pr_auc_95ci": f"{lo:.2f}–{hi:.2f}",
                "precision": prec, "recall": rec, "f1": f1,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/area_week_sgcharts.csv")
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--years", type=int, nargs="+", default=[2018, 2019])
    ap.add_argument("--out", default="results/simple_forecasts.csv")
    args, _ = ap.parse_known_args()  

    t = add_forecasts(complete_weeks(pd.read_csv(args.table), args.threshold))
    res = score(t, args.years)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160):
        print(f"Threshold c={args.threshold} | validation years {args.years}\n")
        print(res.to_string(index=False))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
