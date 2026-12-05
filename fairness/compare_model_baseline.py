#!/usr/bin/env python3
"""Compare the submitted model flags with the prior-week top-five rule.

Both methods are evaluated on the same candidate rows and target labels.
The rule sorts by previous-week dengue case localities (descending), with
planning-area name A–Z as the deterministic tie break, then alerts five rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fairness import bias_audit

EVAL_START = pd.Timestamp("2018-01-01")
EVAL_END = pd.Timestamp("2019-12-31")
ESTATE_ORDER = ["Mature", "Non-mature", "Mainly private"]
REGION_ORDER = ["Central", "East", "North", "North-East", "West"]
BURDEN_ORDER = ["Low", "Medium", "High"]


def compute_comparison(evaluated, history):
    """Return candidate rows with the baseline flag and audit diagnostics."""
    required = [
        "planning_area",
        "target_week",
        "y_true",
        "y_pred",
        "y_score",
        "ura_region",
        "burden_group",
        "hdb_estate_type",
    ]
    bias_audit.require_columns(evaluated, required, "Evaluated model rows")
    x = evaluated.copy()
    x["planning_area"] = bias_audit.area_names(x["planning_area"])
    x["target_week"] = bias_audit.dates(x["target_week"], "target_week", monday=True)
    for column in ["y_true", "y_pred"]:
        x[column] = bias_audit.number(x[column], column, binary=True)
    if x[required].isna().any().any():
        raise bias_audit.AuditError(
            "All candidate rows need complete model outcomes, alerts, scores and groups."
        )
    if not x.target_week.between(EVAL_START, EVAL_END).all():
        raise bias_audit.AuditError("Model rows must be 2018–2019 target weeks only.")
    if x.duplicated(["planning_area", "target_week"]).any():
        raise bias_audit.AuditError(
            "Model rows contain duplicate planning-area / target-week keys."
        )
    if (x[["ura_region", "burden_group", "hdb_estate_type"]] == "Unknown").any().any():
        raise bias_audit.AuditError(
            "A group is unknown: review the supplied area lookup and burden grouping."
        )
    if (
        not set(x.ura_region).issubset(REGION_ORDER)
        or not set(x.burden_group).issubset(BURDEN_ORDER)
        or not set(x.hdb_estate_type).issubset(ESTATE_ORDER)
    ):
        raise bias_audit.AuditError(
            "An unrecognised region, burden or estate group was found."
        )
    sizes = x.groupby("target_week", sort=True).size()
    if (sizes < 5).any():
        raise bias_audit.AuditError(
            "At least one week has fewer than five candidate areas."
        )
    model_alerts = x.groupby("target_week", sort=True).y_pred.sum()
    if not model_alerts.eq(5).all():
        raise bias_audit.AuditError(
            "The supplied model flags must contain exactly five alerts in each candidate week."
        )
    x["previous_week"] = x.target_week - pd.Timedelta(days=7)
    previous = history[["planning_area", "week_start", "n_localities"]].rename(
        columns={
            "week_start": "previous_week",
            "n_localities": "previous_week_localities",
        }
    )
    x = x.merge(
        previous,
        on=["planning_area", "previous_week"],
        how="left",
        validate="one_to_one",
    )
    if x.previous_week_localities.isna().any():
        raise bias_audit.AuditError(
            "A candidate is missing its previous-week locality count; do not assume it is zero."
        )
    x = x.sort_values(
        ["target_week", "previous_week_localities", "planning_area"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    x["baseline_rank"] = x.groupby("target_week", sort=False).cumcount() + 1
    x["baseline_flag"] = (x.baseline_rank <= 5).astype(int)
    tie_weeks, zero_cutoff_weeks = 0, 0
    for _, group in x.groupby("target_week", sort=True):
        cutoff = group.iloc[4].previous_week_localities
        n_above = int((group.previous_week_localities > cutoff).sum())
        n_tied = int((group.previous_week_localities == cutoff).sum())
        tie_weeks += n_tied > 5 - n_above
        zero_cutoff_weeks += cutoff == 0
    if not x.groupby("target_week").baseline_flag.sum().eq(5).all():
        raise AssertionError("The baseline did not assign five alerts per week.")
    diagnostics = {
        "candidate_rows": len(x),
        "target_weeks": int(x.target_week.nunique()),
        "model_alerts": int(x.y_pred.sum()),
        "baseline_alerts": int(x.baseline_flag.sum()),
        "weeks_with_cutoff_ties": int(tie_weeks),
        "weeks_with_zero_cutoff": int(zero_cutoff_weeks),
    }
    return x, diagnostics


def summarize_group(x, dimension, name, overall_recall):
    positives = x.loc[x.y_true == 1]
    count = len(positives)
    caught_model = int(positives.y_pred.sum())
    caught_baseline = int(positives.baseline_flag.sum())
    model_recall = caught_model / count if count else np.nan
    baseline_recall = caught_baseline / count if count else np.nan
    missed_both = int(((positives.y_pred == 0) & (positives.baseline_flag == 0)).sum())
    gap_flag = bool(count and overall_recall - model_recall > 0.10 + 1e-12)
    few_flag = count < 20
    return {
        "dimension": dimension,
        "group": name,
        "area_weeks": len(x),
        "planning_areas": int(x.planning_area.nunique()),
        "new_hotspots": count,
        "model_caught": caught_model,
        "model_missed": count - caught_model,
        "model_recall": model_recall,
        "baseline_caught": caught_baseline,
        "baseline_missed": count - caught_baseline,
        "baseline_recall": baseline_recall,
        "both_missed": missed_both,
        "model_gap_below_overall_pp": (
            100 * (overall_recall - model_recall) if count else np.nan
        ),
        "more_than_10pp_below_overall": gap_flag,
        "fewer_than_20_hotspots": few_flag,
    }


def make_table(x):
    positives = x.loc[x.y_true == 1]
    if positives.empty:
        raise bias_audit.AuditError("No new hotspots are present in the model rows.")
    overall_recall = float(positives.y_pred.mean())
    results = [summarize_group(x, "Overall", "All candidates", overall_recall)]
    for dimension, col, values in [
        ("URA region", "ura_region", REGION_ORDER),
        ("Historical dengue burden", "burden_group", BURDEN_ORDER),
        ("Estate group", "hdb_estate_type", ESTATE_ORDER),
    ]:
        for value in values:
            results.append(
                summarize_group(
                    x.loc[x[col] == value], dimension, value, overall_recall
                )
            )
    return pd.DataFrame(results)


def make_chart(table, output):
    colors = {"Model": "#136f78", "Prior-week top-five": "#d17b36"}
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 5.5), sharex=True, layout="constrained"
    )
    for ax, dim in zip(
        axes, ["URA region", "Historical dengue burden", "Estate group"]
    ):
        part = table.loc[table.dimension == dim].copy().reset_index(drop=True)
        y = np.arange(len(part))
        width = 0.32
        for offset, col, label in [
            (-width / 2, "model_recall", "Model"),
            (width / 2, "baseline_recall", "Prior-week top-five"),
        ]:
            vals = part[col].to_numpy(dtype=float)
            bars = ax.barh(
                y + offset,
                np.nan_to_num(vals, nan=0),
                height=width,
                color=colors[label],
                label=label,
            )
            for bar, value in zip(bars, vals):
                if np.isfinite(value):
                    ax.text(
                        value + 0.012,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:.0%}",
                        va="center",
                        fontsize=8.5,
                    )
        ax.set_yticks(
            y,
            [f"{r['group']} (n={int(r['new_hotspots'])})" for _, r in part.iterrows()],
        )
        ax.invert_yaxis()
        ax.set_title(dim, loc="left", weight="bold", fontsize=11)
        ax.set_xlim(0, 1.13)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(
        "New-hotspot recall: model versus prior-week top-five rule\n2018–2019 candidate area-weeks",
        x=0.01,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=10
    )
    fig.savefig(output, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_report(table, diagnostics, output):
    overall = table.iloc[0]
    regions = table[(table.dimension == "URA region") & table.model_recall.notna()]
    lowest_region = regions.loc[regions.model_recall.idxmin()]
    low = table[
        (table.dimension == "Historical dengue burden") & (table.group == "Low")
    ].iloc[0]
    private = table[
        (table.dimension == "Estate group") & (table.group == "Mainly private")
    ].iloc[0]

    def phrase(r):
        return (
            f"model {int(r.model_caught)}/{int(r.new_hotspots)} ({r.model_recall:.1%}); "
            f"baseline {int(r.baseline_caught)}/{int(r.new_hotspots)} ({r.baseline_recall:.1%})"
        )

    def sample_note(r):
        return (
            " The group has fewer than 20 new hotspots and is too small to judge."
            if r.fewer_than_20_hotspots
            else ""
        )

    low_model_gap = (
        "more than 10" if low.more_than_10pp_below_overall else "no more than 10"
    )
    low_baseline_gap = (
        "more than 10"
        if overall.baseline_recall - low.baseline_recall > 0.10 + 1e-12
        else "no more than 10"
    )
    flagged = table[(table.dimension != "Overall") & table.more_than_10pp_below_overall]
    enough = flagged[~flagged.fewer_than_20_hotspots]
    if enough.empty:
        service_note = (
            "No group met the more-than-10-percentage-point flag with at least 20 "
            "new hotspots, so these results do not establish that any group is under-served."
        )
    else:
        names = ", ".join(
            f"{row['dimension']}: {row['group']}" for _, row in enough.iterrows()
        )
        service_note = (
            "Groups meeting the more-than-10-percentage-point flag with at least 20 "
            f"new hotspots are {names}. This is a screening signal, not proof of under-service."
        )
    lines = [
        "# DengueWatch model and prior-week baseline: 2018–2019",
        "",
        f"Across {diagnostics['candidate_rows']:,} candidate area-weeks and {diagnostics['target_weeks']} weeks, "
        f"there were {int(overall.new_hotspots)} new hotspots. The model caught "
        f"{int(overall.model_caught)} ({overall.model_recall:.1%}) and the prior-week top-five rule caught "
        f"{int(overall.baseline_caught)} ({overall.baseline_recall:.1%}). Both missed "
        f"{int(overall.both_missed)} of the same hotspots. Each method issued exactly five alerts per candidate week.",
        "",
        f"**Regions.** {lowest_region['group']} had the lowest model recall: {phrase(lowest_region)}. "
        f"Both methods missed {int(lowest_region.both_missed)} of the same hotspots there."
        f"{sample_note(lowest_region)}",
        "",
        f"**Historical burden.** Low-burden areas: {phrase(low)}. The model is {low_model_gap} percentage points "
        f"below its overall recall here; the baseline is {low_baseline_gap} percentage points below its own overall recall."
        f"{sample_note(low)}",
        "",
        f"**Estate groups.** Mainly private: {phrase(private)}.{sample_note(private)} "
        "The groups are planning-area classifications based on the supplied draft and the task owner’s nine specified mainly private areas; "
        "they do not imply that every address within an area has that housing type.",
        "",
        f"**Interpretation.** {service_note} A shared miss or gap is useful evidence for investigation, but it does not establish "
        "that the data rather than the model caused the difference. Differences may reflect several factors. "
        "A group is flagged when model recall is more than 10 percentage points below overall; groups with fewer "
        "than 20 new hotspots are marked too few to judge.",
        "",
        "**Method.** Every validation prediction is an existing new-hotspot candidate. "
        "The rule ranks those same candidates by `n_localities` from target week minus seven days, "
        "descending, and breaks ties alphabetically by planning-area name. `n_localities` counts case locations, "
        "not individual cases. Exactly five candidates are alerted even when some selected counts are zero. "
        f"The fifth-place cutoff was tied in {diagnostics['weeks_with_cutoff_ties']} of {diagnostics['target_weeks']} weeks "
        f"and was zero in {diagnostics['weeks_with_zero_cutoff']} weeks. "
        "Burden uses 2014–2017 and outcomes use 2018–2019; the 2020 test year is not evaluated.",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-week", required=True)
    parser.add_argument(
        "--model-results", required=True, help="Folder written by bias_audit.py model"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result_dir = Path(args.model_results)
    info = json.loads((result_dir / "run_info.json").read_text(encoding="utf-8"))
    if (
        info.get("mode") != "model"
        or info.get("scope") != "all"
        or info.get("decision_threshold") is not None
    ):
        raise bias_audit.AuditError(
            "Run the model audit with scope=all and supplied binary flags, without a threshold."
        )
    if (
        info.get("evaluation_start") != "2018-01-01"
        or info.get("evaluation_end") != "2019-12-31"
    ):
        raise bias_audit.AuditError("Use the 2018–2019 validation period.")
    if info.get("rows_excluded_in_period") != 0:
        raise bias_audit.AuditError(
            "Model audit excluded candidate rows. Resolve missing values before comparing."
        )
    evaluated = pd.read_csv(result_dir / "evaluated_rows.csv", encoding="utf-8-sig")
    if len(evaluated) != info["rows_evaluated"]:
        raise bias_audit.AuditError("Evaluated rows do not match run_info.json.")
    history = bias_audit.load_history(args.area_week)
    rows, diagnostics = compute_comparison(evaluated, history)
    table = make_table(rows)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "comparison_rows.csv", index=False, date_format="%Y-%m-%d")
    table.to_csv(output / "comparison_table.csv", index=False, float_format="%.6f")
    (output / "comparison_run_info.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    make_chart(table, output / "recall_model_vs_baseline.png")
    make_report(table, diagnostics, output / "comparison_report.md")
    overall = table.iloc[0]
    print(
        f"Compared {diagnostics['candidate_rows']:,} candidate area-weeks across {diagnostics['target_weeks']} weeks."
    )
    print(
        f"New hotspots: {int(overall.new_hotspots)}; model caught {int(overall.model_caught)} ({overall.model_recall:.1%}); "
        f"baseline caught {int(overall.baseline_caught)} ({overall.baseline_recall:.1%})."
    )
    print(f"Both missed {int(overall.both_missed)} of the same hotspots.")
    print(
        f"Ties at the baseline cutoff: {diagnostics['weeks_with_cutoff_ties']} weeks; "
        f"zero cutoff: {diagnostics['weeks_with_zero_cutoff']} weeks."
    )
    print("Comparison saved in", output.resolve())


if __name__ == "__main__":
    main()
