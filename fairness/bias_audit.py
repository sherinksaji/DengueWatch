#!/usr/bin/env python3
"""Audit DengueWatch hotspot forecasts across places and historical burden.

This file does not train a model.  It evaluates out-of-sample predictions.
The project defines a hotspot as >= 3 affected *localities*, not 3 people.
Run `python bias_audit.py --help` or read README.md for examples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

GROUP_NAMES = {
    "ura_region": "URA region",
    "burden_group": "Historical dengue burden",
    "hdb_estate_type": "HDB estate classification",
}
UNKNOWN = "Unknown"
METRICS = ["recall", "false_negative_rate", "false_positive_rate", "precision", "f1", "alert_rate", "average_precision"]
REGIONS = {"CENTRAL": "Central", "EAST": "East", "NORTH": "North", "NORTH EAST": "North-East", "WEST": "West"}


class AuditError(ValueError):
    """An input problem which the user can fix."""


def require_columns(df, names, file_description):
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise AuditError(f"{file_description} is missing required columns: {', '.join(missing)}. "
                         f"Available: {', '.join(map(str, df.columns))}")


def read_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise AuditError(f"Cannot read {path}: {e}") from e


def area_names(values):
    return values.astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True).replace("", pd.NA)


def dates(values, name, monday=False):
    raw = values.astype("string").str.strip().replace("", pd.NA)
    parsed = pd.to_datetime(raw, errors="coerce", format="mixed")
    invalid = raw.notna() & parsed.isna()
    if invalid.any():
        raise AuditError(f"{name} has unrecognised dates, e.g. {raw[invalid].iloc[0]!r}. Use YYYY-MM-DD.")
    try:
        parsed = parsed.dt.tz_localize(None).dt.normalize()
    except (AttributeError, TypeError):
        raise AuditError(f"{name} must use date-only values in YYYY-MM-DD format.")
    if monday and (parsed.dropna().dt.day_of_week != 0).any():
        raise AuditError(f"{name} must contain Monday week-start dates, matching the project area-week table.")
    return parsed


def number(values, name, binary=False, nonnegative=False, integer=False):
    raw = values.astype("string").str.strip().replace("", pd.NA)
    out = pd.to_numeric(raw, errors="coerce").astype(float)
    bad = raw.notna() & (out.isna() | ~np.isfinite(out))
    if bad.any():
        raise AuditError(f"{name} contains an invalid numeric value, e.g. {raw[bad].iloc[0]!r}.")
    if binary and (~out.dropna().isin([0, 1])).any():
        raise AuditError(f"{name} must contain only 0, 1, or blanks.")
    if nonnegative and (out.dropna() < 0).any():
        raise AuditError(f"{name} must not contain negative counts.")
    if integer and ((out.dropna() % 1) != 0).any():
        raise AuditError(f"{name} must contain whole-number locality counts.")
    return out


def load_history(path):
    t = read_csv(path)
    require_columns(t, ["planning_area", "week_start", "n_localities"], "Area-week CSV")
    t = t[["planning_area", "week_start", "n_localities"]].copy()
    t["planning_area"] = area_names(t["planning_area"])
    t["week_start"] = dates(t["week_start"], "area-week week_start", monday=True)
    t["n_localities"] = number(t["n_localities"], "n_localities", nonnegative=True, integer=True)
    if t[["planning_area", "week_start"]].isna().any().any():
        raise AuditError("Every historical row needs planning_area and week_start.")
    if t.duplicated(["planning_area", "week_start"]).any():
        raise AuditError("Area-week CSV contains repeated planning_area + week_start keys. Resolve duplicates first.")
    if t.empty:
        raise AuditError("Area-week CSV has no rows.")
    return t.sort_values(["planning_area", "week_start"]).reset_index(drop=True)


def clean_region(v):
    if pd.isna(v) or not str(v).strip():
        return UNKNOWN
    key = " ".join(str(v).upper().replace("-", " ").split())
    key = key.removesuffix(" REGION").strip()
    if key in {"UNKNOWN", "UNMAPPED", "N/A", "NA"}:
        return UNKNOWN
    if key not in REGIONS:
        raise AuditError(f"Unrecognised URA region {v!r}; use Central, East, North, North-East, West, or blank.")
    return REGIONS[key]


def clean_estate(v):
    if pd.isna(v) or not str(v).strip():
        return UNKNOWN
    key = " ".join(str(v).upper().replace("-", " ").split())
    if key in {"UNKNOWN", "UNMAPPED", "N/A", "NA", "MIXED"}:
        return UNKNOWN
    if key == "MATURE":
        return "Mature"
    if key in {"NON MATURE", "NONMATURE"}:
        return "Non-mature"
    if key in {"MAINLY PRIVATE", "PRIVATE"}:
        return "Mainly private"
    raise AuditError(f"Unrecognised HDB estate type {v!r}; use Mature, Non-mature, Mainly private, Unknown, or blank.")


def load_groups(path):
    g = read_csv(path)
    require_columns(g, ["planning_area", "ura_region", "hdb_estate_type"], "Group lookup")
    g = g[["planning_area", "ura_region", "hdb_estate_type"]].copy()
    g["planning_area"] = area_names(g["planning_area"])
    if g["planning_area"].isna().any():
        raise AuditError("Every row in the group lookup needs a planning_area.")
    if g["planning_area"].duplicated().any():
        raise AuditError("Group lookup contains duplicate planning areas. Supply one row per area.")
    g["ura_region"] = g["ura_region"].map(clean_region)
    g["hdb_estate_type"] = g["hdb_estate_type"].map(clean_estate)
    return g


def calculate_burden(history, start, end, hotspot_threshold, min_weeks):
    """Freeze groups using one historical mean per area; equal values stay together."""
    h = history[(history.week_start >= start) & (history.week_start <= end)].copy()
    if h.empty:
        raise AuditError("There are no historical records in the requested history window.")
    h = h.dropna(subset=["n_localities"])
    if h.empty:
        raise AuditError("All locality counts in the historical window are missing.")
    h["hot"] = (h.n_localities >= hotspot_threshold).astype(int)
    burden = h.groupby("planning_area", as_index=False).agg(
        observed_history_weeks=("hot", "size"), historical_hotspot_weeks=("hot", "sum"),
        hotspot_week_fraction=("hot", "mean"))
    burden["expected_calendar_weeks"] = len(pd.date_range(start, end, freq="W-MON"))
    burden["history_coverage"] = burden.observed_history_weeks / burden.expected_calendar_weeks
    valid = burden.observed_history_weeks >= min_weeks
    if valid.sum() < 3:
        raise AuditError("Fewer than 3 planning areas have enough historical observations to define burden groups. "
                         "Check the date window or --min-history-weeks.")
    # Quantiles are computed over *areas*, not area-weeks. Equal scores stay in the same group.
    q1, q2 = burden.loc[valid, "hotspot_week_fraction"].quantile([1/3, 2/3]).to_numpy()
    x = burden["hotspot_week_fraction"]
    burden["burden_group"] = np.select([valid & (x <= q1), valid & (x <= q2), valid],
                                        ["Low", "Medium", "High"], default=UNKNOWN)
    return burden, float(q1), float(q2)


def make_baseline(history, hotspot_threshold, eval_start=None, eval_end=None):
    """Join t to t+7 explicitly. Expand the calendar without filling missing weeks."""
    first = history.week_start.min()
    last = history.week_start.max()
    if eval_start is not None:
        first = min(first, pd.Timestamp(eval_start) - pd.Timedelta(days=7))
    if eval_end is not None:
        last = max(last, pd.Timestamp(eval_end))
    first = first - pd.Timedelta(days=first.weekday())
    weeks = pd.date_range(first, last, freq="W-MON")
    index = pd.MultiIndex.from_product([history.planning_area.unique(), weeks], names=["planning_area", "week_start"])
    history = history.set_index(["planning_area", "week_start"]).reindex(index).reset_index()
    t = history.copy().rename(columns={"week_start": "issue_week", "n_localities": "current_localities"})
    t["target_week"] = t["issue_week"] + pd.Timedelta(days=7)
    future = history.rename(columns={"week_start": "target_week", "n_localities": "next_localities"})
    t = t.merge(future, on=["planning_area", "target_week"], how="left", validate="one_to_one")
    for lag in (1, 2):
        prev = history.rename(columns={"week_start": "issue_week", "n_localities": f"lag{lag}"}).copy()
        prev["issue_week"] += pd.Timedelta(days=7 * lag)
        t = t.merge(prev, on=["planning_area", "issue_week"], how="left", validate="one_to_one")
    t["y_true"] = np.where(t.next_localities.notna(), (t.next_localities >= hotspot_threshold).astype(float), np.nan)
    t["y_score"] = np.where(t.current_localities.notna(), (t.current_localities >= hotspot_threshold).astype(float), np.nan)
    known_last3 = t[["current_localities", "lag1", "lag2"]].notna().all(axis=1)
    t["new_eligible"] = np.where(known_last3,
                                  (t[["current_localities", "lag1", "lag2"]] < hotspot_threshold).all(axis=1).astype(float),
                                  np.nan)
    return t[["planning_area", "issue_week", "target_week", "y_true", "y_score", "new_eligible"]]


def average_precision(y, score):
    """Non-interpolated AP; all tied scores are evaluated at one threshold."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    if not len(y) or not np.isfinite(s).all() or y.sum() == 0:
        return np.nan
    idx = np.argsort(-s, kind="mergesort")
    y, s = y[idx], s[idx]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    tp = np.cumsum(y)[ends]
    recall = tp / y.sum()
    precision = tp / (ends + 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def safe_div(a, b):
    return float(a / b) if b else np.nan


def compute_metrics(frame, min_n, min_pos, min_neg):
    y = frame.y_true.to_numpy(dtype=int)
    p = frame.y_pred.to_numpy(dtype=int)
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    n, pos, neg = len(frame), tp + fn, tn + fp
    reasons = []
    if n < min_n: reasons.append(f"n<{min_n}")
    if pos < min_pos: reasons.append(f"positives<{min_pos}")
    if neg < min_neg: reasons.append(f"negatives<{min_neg}")
    if pos == 0: reasons.append("recall and FNR undefined: no actual hotspots")
    if neg == 0: reasons.append("FPR undefined: no actual non-hotspots")
    if tp + fp == 0: reasons.append("precision undefined: no alerts")
    return {
        "n_area_weeks": n, "n_areas": frame.planning_area.nunique(), "n_weeks": frame.target_week.nunique(),
        "actual_hotspots": pos, "actual_non_hotspots": neg, "alerts": tp + fp,
        "prevalence": safe_div(pos, n), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": safe_div(tp, pos), "false_negative_rate": safe_div(fn, pos),
        "false_positive_rate": safe_div(fp, neg), "precision": safe_div(tp, tp + fp),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn), "alert_rate": safe_div(tp + fp, n),
        "average_precision": average_precision(y, frame.y_score) if "y_score" in frame else np.nan,
        "small_or_undefined": bool(reasons), "notes": "; ".join(reasons),
    }


def bootstrap_intervals(frame, column, repetitions, seed):
    """Resample whole target weeks, keeping all planning areas for a week together."""
    result = {}
    if repetitions == 0:
        return result
    d = frame[["target_week", column, "y_true", "y_pred"]].copy()
    d["tp"] = ((d.y_true == 1) & (d.y_pred == 1)).astype(int)
    d["fn"] = ((d.y_true == 1) & (d.y_pred == 0)).astype(int)
    d["fp"] = ((d.y_true == 0) & (d.y_pred == 1)).astype(int)
    d["tn"] = ((d.y_true == 0) & (d.y_pred == 0)).astype(int)
    grouped = d.groupby(["target_week", column], observed=True)[["tp", "fn", "fp", "tn"]].sum()
    weeks = sorted(d.target_week.unique()); groups = sorted(d[column].unique())
    grid = pd.MultiIndex.from_product([weeks, groups], names=["target_week", column])
    grouped = grouped.reindex(grid, fill_value=0)
    matrices = {k: grouped[k].to_numpy().reshape(len(weeks), len(groups)) for k in ["tp", "fn", "fp", "tn"]}
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(weeks), np.full(len(weeks), 1/len(weeks)), size=repetitions)
    arrays = {k: weights @ v for k, v in matrices.items()}
    tp, fn, fp, tn = (arrays[k] for k in ["tp", "fn", "fp", "tn"])
    for name, numerator, denominator in [("recall", tp, tp+fn), ("false_negative_rate", fn, tp+fn),
                                         ("false_positive_rate", fp, fp+tn)]:
        values = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0)
        for i, group in enumerate(groups):
            valid = values[:, i][np.isfinite(values[:, i])]
            # Do not present a confident interval if many resamples cannot define the metric.
            if len(valid) >= max(30, int(np.ceil(repetitions / 2))):
                lo, hi = np.percentile(valid, [2.5, 97.5])
            else:
                lo, hi = np.nan, np.nan
            result[(group, name)] = (float(lo), float(hi), len(valid))
    return result


def build_group_tables(df, args):
    rows, gaps = [], []
    for i, (column, display) in enumerate(GROUP_NAMES.items()):
        ci = bootstrap_intervals(df, column, args.bootstrap, args.seed + i)
        for group, part in df.groupby(column, sort=True, dropna=False):
            row = {"stratum": display, "group": group, **compute_metrics(part, args.min_n, args.min_positive, args.min_negative)}
            for metric in ("recall", "false_negative_rate", "false_positive_rate"):
                lo, hi, valid = ci.get((group, metric), (np.nan, np.nan, 0))
                row[f"{metric}_ci_low"] = lo; row[f"{metric}_ci_high"] = hi; row[f"{metric}_bootstrap_valid"] = valid
            rows.append(row)
        sub = pd.DataFrame([r for r in rows if r["stratum"] == display and r["group"] != UNKNOWN])
        for metric in METRICS:
            valid = sub.dropna(subset=[metric]) if len(sub) else sub
            if len(valid) >= 2:
                smallest = valid.loc[valid[metric].idxmin()]; largest = valid.loc[valid[metric].idxmax()]
                tied = np.isclose(largest[metric], smallest[metric])
                gaps.append({"stratum": display, "metric": metric, "groups_compared": len(valid),
                             "lowest_group": "All defined groups (tied)" if tied else smallest["group"], "lowest_value": smallest[metric],
                             "highest_group": "All defined groups (tied)" if tied else largest["group"], "highest_value": largest[metric],
                             "max_minus_min": largest[metric] - smallest[metric],
                             "any_small_or_undefined_group": bool(valid.small_or_undefined.any())})
            else:
                gaps.append({"stratum": display, "metric": metric, "groups_compared": len(valid),
                             "lowest_group": "", "lowest_value": np.nan, "highest_group": "",
                             "highest_value": np.nan, "max_minus_min": np.nan,
                             "any_small_or_undefined_group": bool(valid.small_or_undefined.any()) if len(valid) else False})
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def pct(x):
    return "not defined" if pd.isna(x) else f"{100*x:.1f}%"


def readable_path(path):
    """Use a portable relative path in run metadata when possible."""
    p = Path(path)
    if not p.is_absolute():
        return str(p)
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def write_plot(metrics, out, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.0), sharex=True, layout="constrained")
    colors = ["#147d80", "#d17b36", "#5c65a8"]
    for ax, (col, label), color in zip(axes, GROUP_NAMES.items(), colors):
        part = metrics[(metrics.stratum == label) & (metrics.group != UNKNOWN)].copy()
        part = part[part.recall.notna()].sort_values("recall")
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
        if part.empty:
            ax.text(.5, .5, "No mapped groups\navailable", ha="center", va="center", transform=ax.transAxes, color="#666")
            ax.set_yticks([])
        else:
            bars = ax.barh(part.group, part.recall, color=color, height=.62)
            for bar, value in zip(bars, part.recall):
                ax.text(min(value + .015, .98), bar.get_y()+bar.get_height()/2, f"{value:.0%}", va="center", fontsize=9)
        ax.set_xlim(0, 1.12); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", alpha=.18); ax.set_axisbelow(True)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(axis="y", length=0)
    title_source = "Same-as-last-week baseline" if info["mode"] == "baseline" else "Supplied model"
    fig.suptitle(f"Hotspot recall by group — {title_source}\n"
                 f"Target weeks {info['evaluation_start']} to {info['evaluation_end']} | Scope: {info['scope']}",
                 fontsize=14, fontweight="bold", ha="left", x=.01)
    fig.text(.01, -.02, "Recall = correctly predicted hotspots / actual hotspots. Unknown groups are excluded from the chart.", fontsize=9)
    fig.savefig(out, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(out, metrics, gaps, info):
    model_name = "Same-as-last-week baseline" if info["mode"] == "baseline" else "Model predictions supplied by the team"
    lines = ["# DengueWatch: bias audit", "", f"**Forecasts:** {model_name}",
             f"**Evaluation target weeks:** {info['evaluation_start']} to {info['evaluation_end']}",
             f"**Scope:** {info['scope']}; **evaluated area-weeks:** {info['rows_evaluated']:,}.",
             f"**Historical burden window:** {info['history_start']} to {info['history_end']}, frozen before the forecasts.",
             f"**Hotspot definition:** at least {info['hotspot_threshold']} affected localities in a planning area in a week.",
             "", "## Group results", "", "An empty rate means it is mathematically undefined.", ""]
    for display in GROUP_NAMES.values():
        table = metrics[metrics.stratum == display]
        lines += [f"### {display}", "", "| Group | Area-weeks | Actual hotspots | Recall | Missed-hotspot rate | False-alarm rate | Precision | PR-AUC (AP) | Notes |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for _, r in table.iterrows():
            lines.append(f"| {r['group']} | {r.n_area_weeks} | {r.actual_hotspots} | {pct(r.recall)} | {pct(r.false_negative_rate)} | {pct(r.false_positive_rate)} | {pct(r.precision)} | {pct(r.average_precision)} | {r.notes or '—'} |")
        g = gaps[(gaps.stratum == display) & (gaps.metric == "false_negative_rate")].iloc[0]
        if pd.notna(g.max_minus_min) and np.isclose(g.max_minus_min, 0):
            lines += ["", f"All mapped groups have the same missed-hotspot rate ({pct(g.lowest_value)}). Equal rates do not necessarily mean good performance."]
        elif pd.notna(g.max_minus_min):
            lines += ["", f"Missed-hotspot rate span: **{100*g.max_minus_min:.1f} percentage points**, from {g.lowest_group} to {g.highest_group}; Unknown is excluded."]
        else:
            lines += ["", "No between-group missed-hotspot comparison is available (fewer than two mapped groups have defined rates)."]
        lines.append("")
    lines += ["## How to read these results", "",
              "- Recall = TP / (TP + FN): share of actual hotspots detected. A low recall means more hotspots were missed.",
              "- Missed-hotspot rate (false-negative rate) = FN / (TP + FN) = 1 − recall, when hotspots exist.",
              "- False-alarm rate (FPR) = FP / (FP + TN): share of actual non-hotspots incorrectly flagged.",
              "- Precision = TP / (TP + FP): share of alerts that were actual hotspots. PR-AUC is average precision, based on ranking scores.",
              "- A span compares the highest and lowest defined group rates; it is descriptive and is not a fairness verdict or proof of causation.",
              "- Group proportions are over area-weeks, not people or dengue cases. Groups may have different baseline hotspot rates.",
              "- Historical burden is the fraction of observed training-period weeks with a hotspot. Missing weeks are excluded, not treated as zero. The one-third/two-third cutoffs are computed across eligible areas, and ties stay together.",
              "- Week-resampling 95% intervals in the CSV keep all areas in the same week together; they assume weeks are exchangeable and do not fully account for time dependence or uncertainty from sampling areas. Intervals do not directly test a between-group difference.",
              "- Small-group/zero-denominator flags are shown in the table. Unknown HDB labels are not interpreted as a mature/non-mature comparison.",
              "- This audit does not establish why differences occur, measure unreported dengue, or measure individual fairness.", "",
              "## Coverage and limitations", "",
              f"- Rows outside the target period: {info['rows_outside_evaluation']:,}. Rows within the period excluded: {info['rows_excluded_in_period']:,} "
              f"({info['rows_missing_required']:,} missing required inputs; {info['rows_not_new_eligible']:,} known ineligible; {info['rows_unknown_new_eligibility']:,} unknown eligibility).",
              f"- Evaluated rows with unknown region: {info['unknown_region_rows']:,}; unknown historical burden: {info['unknown_burden_rows']:,}; unknown HDB classification: {info['unknown_estate_rows']:,}.",
              f"- Target labels checked against the supplied area-week table: {info['verified_target_rows']:,}; "
              f"no matching observed locality count: {info['unverified_target_rows']:,}.",
              f"- Forecast timing: {info['issue_date_assumption']} The audit cannot independently establish when the underlying observations became available.",
              "- Review the group lookup and source data, including geographic overlap, missing weeks, reporting and surveillance practices, and changes over time before making claims.",
              ("- Model alerts use the supplied binary prediction column; no score threshold was applied. This program cannot verify how the model was trained."
               if info["mode"] == "model" and info["decision_threshold"] is None else
               "- Choose the model decision threshold using a validation set before evaluating the untouched test period. This program cannot verify how a supplied model was trained."), ""]
    if info["mode"] == "baseline":
        lines += ["**This run evaluates a simple persistence baseline, not the team's final machine-learning model.**", ""]
    (out / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def prepare_predictions(args, history):
    if args.mode == "baseline":
        pred = make_baseline(history, args.hotspot_threshold, args.eval_start, args.eval_end)
        pred["y_pred"] = pred["y_score"]
        issue_assumption = "The issue week is the week before the target week; data from that week must be available when the forecast is made."
    else:
        pred = read_csv(args.predictions)
        require_columns(pred, [args.area_col, args.date_col, args.true_col], "Predictions CSV")
        pred = pred.rename(columns={args.area_col: "planning_area", args.date_col: "target_week", args.true_col: "y_true"})
        score_col = args.score_col or ("y_score" if "y_score" in pred else None)
        pred_col = args.pred_col or ("y_pred" if "y_pred" in pred else None)
        if score_col is None and pred_col is None:
            raise AuditError("Predictions need y_score or y_pred (or specify --score-col / --pred-col).")
        if score_col:
            require_columns(pred, [score_col], "Predictions CSV")
            pred["y_score"] = number(pred[score_col], score_col)
        if pred_col:
            require_columns(pred, [pred_col], "Predictions CSV")
            pred["y_pred"] = number(pred[pred_col], pred_col, binary=True)
            if args.threshold is not None and score_col:
                both = pred.y_score.notna() & pred.y_pred.notna()
                if (pred.loc[both, "y_pred"] != (pred.loc[both, "y_score"] >= args.threshold).astype(int)).any():
                    raise AuditError("Some y_pred values disagree with y_score >= --threshold. Check the supplied decisions or threshold.")
        else:
            if args.threshold is None:
                raise AuditError("Give --threshold fixed on validation data, or provide a binary --pred-col.")
            pred["y_pred"] = np.where(pred.y_score.notna(), (pred.y_score >= args.threshold).astype(float), np.nan)
        if args.issue_col:
            require_columns(pred, [args.issue_col], "Predictions CSV")
            pred["issue_week"] = dates(pred[args.issue_col], args.issue_col)
            issue_assumption = f"Issue date supplied in column {args.issue_col}."
        else:
            pred["issue_week"] = dates(pred.target_week, "target_week", monday=True) - pd.Timedelta(days=7)
            issue_assumption = "No issue date supplied: target_week minus 7 days assumed."
        if args.scope == "new":
            require_columns(pred, [args.eligible_col], "Predictions CSV for --scope new")
            pred["new_eligible"] = number(pred[args.eligible_col], args.eligible_col, binary=True)
    pred["planning_area"] = area_names(pred.planning_area)
    pred["target_week"] = dates(pred.target_week, "target_week", monday=True)
    pred["issue_week"] = dates(pred.issue_week, "issue_week")
    pred["y_true"] = number(pred.y_true, "y_true", binary=True)
    pred["y_pred"] = number(pred.y_pred, "y_pred", binary=True)
    if "y_score" in pred:
        pred["y_score"] = number(pred.y_score, "y_score")
    if pred.target_week.isna().any():
        raise AuditError("Every prediction must have a target_week, even when the outcome is missing.")
    if pred.duplicated(["planning_area", "target_week"]).any():
        raise AuditError("Predictions contain duplicate planning_area + target_week keys. Use one forecast per area and target week.")
    if ((pred.issue_week >= pred.target_week) & pred.issue_week.notna()).any():
        raise AuditError("A forecast issue date is on or after its target week. Check the date columns.")
    return pred, issue_assumption


def run(args):
    if args.hotspot_threshold < 1 or args.min_history_weeks < 1 or args.min_n < 1 or args.min_positive < 0 or args.min_negative < 0:
        raise AuditError("Threshold and minimum history/row counts must be positive; positive/negative minima cannot be negative.")
    if args.bootstrap < 0 or 0 < args.bootstrap < 30:
        raise AuditError("Use --bootstrap 0 to disable intervals, or at least 30 bootstrap repetitions.")
    if args.threshold is not None and not np.isfinite(args.threshold):
        raise AuditError("--threshold must be a finite number.")
    h_start, h_end = pd.Timestamp(args.history_start), pd.Timestamp(args.history_end)
    e_start, e_end = pd.Timestamp(args.eval_start), pd.Timestamp(args.eval_end)
    if h_start > h_end or e_start > e_end:
        raise AuditError("Start dates must be on or before end dates.")
    history = load_history(args.area_week)
    groups = load_groups(args.groups)
    pred, issue_assumption = prepare_predictions(args, history)
    in_period = pred.target_week.between(e_start, e_end)
    outside = int((~in_period).sum())
    pred = pred[in_period].copy()
    if pred.empty:
        raise AuditError("No forecasts fall within the selected evaluation period.")
    required = ["planning_area", "target_week", "issue_week", "y_true", "y_pred"]
    if "y_score" in pred: required.append("y_score")
    missing_required = pred[required].isna().any(axis=1)
    missing = missing_required.copy()
    not_eligible = pd.Series(False, index=pred.index)
    unknown_eligible = pd.Series(False, index=pred.index)
    if args.scope == "new":
        require_columns(pred, ["new_eligible"], "Predictions")
        not_eligible = ~missing_required & (pred.new_eligible == 0)
        unknown_eligible = ~missing_required & pred.new_eligible.isna()
        missing |= not_eligible | unknown_eligible
    excluded = int(missing.sum())
    pred = pred[~missing].copy()
    if pred.empty:
        raise AuditError("No eligible forecasts remain after removing missing required values / applying scope.")
    # A conservative, explicit cutoff check. The cutoff is a week-start date.
    first_issue = pred.issue_week.min()
    if h_end > first_issue:
        raise AuditError(f"Potential time leakage: history-end {h_end.date()} is after the first evaluation issue date {first_issue.date()}. "
                         "Choose a historical window frozen on or before the first issue date.")
    # Where the area-week source also includes the evaluation period, check that
    # supplied outcomes really mean hotspot status in the requested target week.
    check = pred[["planning_area", "target_week", "y_true"]].merge(
        history.rename(columns={"week_start": "target_week"}),
        on=["planning_area", "target_week"], how="left", validate="one_to_one")
    observed = check.n_localities.notna()
    disagreement = observed & (check.y_true != (check.n_localities >= args.hotspot_threshold).astype(int))
    if disagreement.any():
        example = check.loc[disagreement].iloc[0]
        raise AuditError(f"{int(disagreement.sum())} target labels disagree with the area-week hotspot definition "
                         f"(first: {example.planning_area}, {example.target_week.date()}). Check target-week alignment, "
                         "the data source, and --hotspot-threshold.")
    burden, q1, q2 = calculate_burden(history, h_start, h_end, args.hotspot_threshold, args.min_history_weeks)
    # Always use the documented lookup and the frozen historical calculation,
    # even if the prediction CSV also happens to contain columns with these names.
    pred = pred.drop(columns=[c for c in GROUP_NAMES if c in pred.columns])
    pred = pred.merge(groups, on="planning_area", how="left", validate="many_to_one")
    pred = pred.merge(burden[["planning_area", "burden_group"]], on="planning_area", how="left", validate="many_to_one")
    for col in GROUP_NAMES:
        pred[col] = pred[col].fillna(UNKNOWN)
    pred["y_true"] = pred.y_true.astype(int); pred["y_pred"] = pred.y_pred.astype(int)
    metrics, gaps = build_group_tables(pred, args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    info = {
        "mode": args.mode, "scope": args.scope, "prediction_file": readable_path(args.predictions) if args.mode == "model" else "generated from area-week data",
        "area_week_file": readable_path(args.area_week), "group_lookup_file": readable_path(args.groups),
        "evaluation_start": str(e_start.date()), "evaluation_end": str(e_end.date()),
        "observed_target_week_min": str(pred.target_week.min().date()), "observed_target_week_max": str(pred.target_week.max().date()),
        "history_start": str(h_start.date()), "history_end": str(h_end.date()), "first_issue_date": str(first_issue.date()),
        "issue_date_assumption": issue_assumption, "hotspot_threshold": args.hotspot_threshold,
        "decision_threshold": args.threshold if args.mode == "model" else "baseline: current hotspot status",
        "historical_burden_low_cutoff": q1, "historical_burden_high_cutoff": q2,
        "min_history_weeks": args.min_history_weeks, "bootstrap_repetitions": args.bootstrap, "bootstrap_seed": args.seed,
        "rows_outside_evaluation": outside, "rows_excluded_in_period": excluded,
        "rows_missing_required": int(missing_required.sum()), "rows_not_new_eligible": int(not_eligible.sum()),
        "rows_unknown_new_eligibility": int(unknown_eligible.sum()), "rows_evaluated": len(pred),
        "verified_target_rows": int(observed.sum()), "unverified_target_rows": int((~observed).sum()),
        "unknown_region_rows": int((pred.ura_region == UNKNOWN).sum()),
        "unknown_burden_rows": int((pred.burden_group == UNKNOWN).sum()),
        "unknown_estate_rows": int((pred.hdb_estate_type == UNKNOWN).sum()),
    }
    metrics.to_csv(out / "group_metrics.csv", index=False, float_format="%.6f")
    gaps.to_csv(out / "disparity_summary.csv", index=False, float_format="%.6f")
    burden.to_csv(out / "historical_burden.csv", index=False, float_format="%.6f")
    cols = [c for c in ["planning_area", "issue_week", "target_week", "y_true", "y_score", "y_pred", "new_eligible", "ura_region", "burden_group", "hdb_estate_type"] if c in pred]
    pred[cols].to_csv(out / "evaluated_rows.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(out, metrics, gaps, info)
    write_plot(metrics, out / "recall_comparison.png", info)
    print(f"Saved audit in {out.resolve()}")
    print(f"Evaluated {len(pred):,} area-weeks; excluded {excluded:,} within the selected period.")
    print(f"Unknown groups: region {info['unknown_region_rows']:,}, burden {info['unknown_burden_rows']:,}, HDB {info['unknown_estate_rows']:,}.")
    if info["unknown_estate_rows"]:
        print("HDB comparison is incomplete until the team supplies a justified planning-area-to-estate mapping.")
    print(f"Historical burden cutoffs: low <= {q1:.4f}, medium <= {q2:.4f}, high > {q2:.4f}.")
    print("See audit_report.md and group_metrics.csv. Results are descriptive, not proof of bias or causation.")


def build_parser():
    parser = argparse.ArgumentParser(description="Audit DengueWatch next-week hotspot forecasts by geography and historical burden.")
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in [("baseline", "Audit a same-as-last-week baseline."), ("model", "Audit a team's held-out model predictions.")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--area-week", required=True, help="Project history CSV: planning_area, week_start, n_localities.")
        p.add_argument("--groups", default=str(Path(__file__).resolve().parent / "data" / "area_groups.csv"), help="Area-to-region and HDB category CSV.")
        p.add_argument("--history-start", required=True, help="First historical week to use, YYYY-MM-DD.")
        p.add_argument("--history-end", required=True, help="Frozen historical cutoff, on/before first forecast issue date.")
        p.add_argument("--eval-start", required=True, help="First target week to evaluate, YYYY-MM-DD.")
        p.add_argument("--eval-end", required=True, help="Last target week to evaluate, YYYY-MM-DD.")
        p.add_argument("--out", default="results/audit", help="Output directory.")
        p.add_argument("--scope", choices=["all", "new"], default="all", help="All forecasts or new-hotspot-eligible forecasts only.")
        p.add_argument("--hotspot-threshold", type=int, default=3, help="Historical/baseline hotspot cutoff in localities (default 3).")
        p.add_argument("--min-history-weeks", type=int, default=26, help="Observed history weeks required for burden grouping (default 26).")
        p.add_argument("--min-n", type=int, default=30, help="Flag groups smaller than this many area-weeks (default 30).")
        p.add_argument("--min-positive", type=int, default=20, help="Flag groups with fewer actual hotspots (default 20).")
        p.add_argument("--min-negative", type=int, default=20, help="Flag groups with fewer actual non-hotspots (default 20).")
        p.add_argument("--bootstrap", type=int, default=300, help="Week-level bootstrap repetitions (default 300; 0 disables).")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--threshold", type=float, default=None, help="Fixed model-score alert threshold; needed if y_pred is absent.")
        if name == "model":
            p.add_argument("--predictions", required=True, help="Held-out prediction CSV.")
            p.add_argument("--area-col", default="planning_area")
            p.add_argument("--date-col", default="target_week", help="Target week, not issue week.")
            p.add_argument("--true-col", default="y_true")
            p.add_argument("--score-col", default=None, help="Optional ranking-score column; y_score is auto-detected.")
            p.add_argument("--pred-col", default=None, help="Optional binary-decision column; y_pred is auto-detected.")
            p.add_argument("--issue-col", default=None, help="Optional forecast-issue date column; otherwise target week minus 7 days.")
            p.add_argument("--eligible-col", default="new_eligible", help="0/1 new-hotspot eligibility, required for --scope new.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (AuditError, FileNotFoundError, pd.errors.ParserError, ValueError) as e:
        print(f"Input error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
