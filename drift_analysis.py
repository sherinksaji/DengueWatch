"""
DengueWatch drift analysis: did the inputs, the model's scores or the outcome move away from
the training years, and did performance follow?

Reference = the 2014–17 new-hotspot candidate rows the frozen model was trained on.
Compared with the 2018–19 validation rows and the 197 frozen 2020 test rows, and in half-year windows.

  Input drift     PSI (population stability index) and KS statistic per feature
  Score drift     PSI of the model's predicted probability
  Label drift     share of candidates that became a hotspot (base rate)
  Outcome         new hotspots caught with 5 alerts a week, model vs "any case last week"

PSI: < 0.10 stable, 0.10–0.25 watch, > 0.25 drifted (the thresholds serve_batch.py also uses).
Run from the repo root:   python drift_analysis.py
Outputs: results/drift/  drift_by_feature.csv, drift_over_time.csv, drift_report.md,
         drift_by_feature.png, drift_over_time.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import data_engineering.features as fx
import data_engineering.geo_pipeline as gp
import modelling.inference as inference
import evaluation.serve_batch as sb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "drift"
TABLES = [ROOT / "data" / "area_week_sgcharts.csv", ROOT / "data" / "area_week_2020.csv"]
AREAS = ROOT / "data" / "raw" / "planning_areas.geojson"
ARTIFACTS = ROOT / "artifacts"
FEATS = fx.FROZEN_FEATURES
SEASONAL = {"week_sin", "week_cos"}              # change with the calendar by design: not drift
PERIODS = {"Training 2014–17": (2014, 2017), "Validation 2018–19": (2018, 2019), "Test 2020": (2020, 2020)}
BUDGET = 5
MIN_WINDOW_ROWS = 100                          # smaller windows (2014: data gaps) give unreliable PSI
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def ks_stat(a, b) -> float:
    """Two-sample Kolmogorov–Smirnov statistic: largest gap between the two cumulative distributions."""
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    grid = np.union1d(a, b)
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def status(v: float) -> str:
    return "stable" if v < 0.10 else ("watch" if v <= 0.25 else "drifted")


def caught(rows: pd.DataFrame, score: str) -> tuple[int, int]:
    """New hotspots caught when the top BUDGET candidates by `score` are alerted each week (ties A–Z)."""
    hits = 0
    for _, g in rows.groupby("target_week"):
        top = g.sort_values([score, "planning_area"], ascending=[False, True], kind="mergesort").head(BUDGET)
        hits += int(top["y_next"].sum())
    return hits, int(rows["y_next"].sum())


def load_rows() -> pd.DataFrame:
    areas = gp.residential_only(gp.load_planning_areas(AREAS))
    table = fx.load_table(TABLES)
    table = table[table["planning_area"].isin(set(areas["planning_area"]))]
    t = fx.build_features(table, areas)
    rows = t[t["new_eligible"] & t["y_next"].notna()].dropna(subset=FEATS).copy()
    rows["year"] = rows["target_week"].dt.year
    rows = rows[rows["year"].between(2014, 2019)]
    # 2020: exactly the 197 frozen test rows (target weeks 17 Feb – 6 Jul 2020, the independent source's coverage)
    test_keys = pd.read_csv(ROOT / "results" / "independent_test" / "test_rf_predictions.csv",
                            parse_dates=["target_week"])[["planning_area", "target_week", "rf_probability"]]
    test = t.merge(test_keys, on=["planning_area", "target_week"])
    test["year"] = 2020
    rows = pd.concat([rows, test], ignore_index=True)
    rows["prob"] = inference.predict(rows, ARTIFACTS)
    chk = rows.dropna(subset=["rf_probability"])
    assert len(chk) == 197 and np.allclose(chk["prob"], chk["rf_probability"], atol=1e-9), "2020 scores differ from the frozen test predictions"
    rows["rule"] = rows["n_localities"]
    half = np.where(rows["target_week"].dt.month <= 6, "H1", "H2")
    rows["window"] = np.where(rows["year"] == 2020, "2020 test", rows["year"].astype(str) + "-" + half)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    train = rows[rows["year"].between(2014, 2017)]
    ref = sb.reference_from_matrix(train[FEATS + ["prob"]].to_numpy(float), FEATS + ["prob"])

    # ---- 1. per feature, per period
    recs = []
    for name, (y0, y1) in PERIODS.items():
        if name.startswith("Training"):
            continue
        cur = rows[rows["year"].between(y0, y1)]
        for f in FEATS + ["prob"]:
            if f in SEASONAL:
                continue
            p = sb.psi(ref[f], cur[f])
            recs.append({"period": name, "feature": "model score (prob)" if f == "prob" else f,
                         "psi": round(p, 3), "ks": round(ks_stat(train[f].to_numpy(float), cur[f].to_numpy(float)), 3),
                         "train_mean": round(train[f].mean(), 3), "period_mean": round(cur[f].mean(), 3),
                         "status": status(p)})
    by_feature = pd.DataFrame(recs)
    by_feature.to_csv(OUT / "drift_by_feature.csv", index=False)

    # ---- 2. label drift and outcome per period
    summary = []
    for name, (y0, y1) in PERIODS.items():
        cur = rows[rows["year"].between(y0, y1)]
        m_hit, n_hot = caught(cur, "prob")
        r_hit, _ = caught(cur, "rule")
        summary.append({"period": name, "candidate_rows": len(cur), "weeks": cur["target_week"].nunique(),
                        "new_hotspots": n_hot, "base_rate": round(n_hot / len(cur), 4),
                        "mean_score": round(cur["prob"].mean(), 4),
                        "model_caught": m_hit, "rule_caught": r_hit,
                        "model_recall": round(m_hit / n_hot, 3) if n_hot else np.nan,
                        "rule_recall": round(r_hit / n_hot, 3) if n_hot else np.nan})
    periods = pd.DataFrame(summary)
    periods.to_csv(OUT / "drift_by_period.csv", index=False)

    # ---- 3. half-year windows
    win = []
    for w, cur in rows.groupby("window"):
        m_hit, n_hot = caught(cur, "prob")
        r_hit, _ = caught(cur, "rule")
        win.append({"window": w, "rows": len(cur), "new_hotspots": n_hot,
                    "base_rate": round(n_hot / len(cur), 4),
                    "psi_n_localities": round(sb.psi(ref["n_localities"], cur["n_localities"]), 3),
                    "psi_score": round(sb.psi(ref["prob"], cur["prob"]), 3),
                    "model_caught": m_hit, "rule_caught": r_hit})
    over_time = pd.DataFrame(win).sort_values("window")
    over_time["enough_rows"] = over_time["rows"] >= MIN_WINDOW_ROWS
    over_time.to_csv(OUT / "drift_over_time.csv", index=False)

    figures(by_feature, over_time[over_time["enough_rows"]].reset_index(drop=True))
    report(by_feature, periods, over_time)
    print(periods.to_string(index=False))
    print(by_feature.to_string(index=False))
    print(f"\nWrote {OUT}")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _thresholds(ax, vertical: bool):
    for v, lab in ((0.10, "watch 0.10"), (0.25, "drifted 0.25")):
        (ax.axvline if vertical else ax.axhline)(v, color=MUTED, lw=1, ls="--", zorder=1)


def figures(by_feature: pd.DataFrame, over_time: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: PSI per feature, validation vs test
    piv = by_feature.pivot(index="feature", columns="period", values="psi")
    piv = piv.loc[piv.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(piv))
    h = 0.38
    ax.barh(y + h / 2, piv["Validation 2018–19"], height=h - 0.04, color=BLUE, label="Validation 2018–19", zorder=2)
    ax.barh(y - h / 2, piv["Test 2020"], height=h - 0.04, color=ORANGE, label="Test 2020", zorder=2)
    _thresholds(ax, vertical=True)
    for yi, v in zip(y, piv["Test 2020"]):
        if v > 0.25:
            ax.text(v + 0.04, yi - h / 2, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, piv.index)
    ax.set_xlim(0, piv.max().max() * 1.12)
    ax.set_xlabel("PSI vs training years 2014–17   (dashed: 0.10 watch, 0.25 drifted)", color=INK, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Input and score drift by feature (new-hotspot candidates)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "drift_by_feature.png", dpi=160)
    plt.close(fig)

    # Figure 2: drift by half-year (top) and how common new hotspots were (bottom), same x
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(over_time))
    ax.plot(x, over_time["psi_score"], color=BLUE, lw=2, marker="o", ms=4, label="Model score", zorder=3)
    ax.plot(x, over_time["psi_n_localities"], color=ORANGE, lw=2, marker="o", ms=4,
            label="Case locations this week", zorder=3)
    _thresholds(ax, vertical=False)
    ax.set_ylabel("PSI vs 2014–17", color=INK, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    ax.set_title("Drift by half-year: the score drifts when dengue surges (dashed: 0.10 watch, 0.25 drifted)",
                 color=INK, fontsize=11, loc="left")
    bx.bar(x, over_time["base_rate"] * 100, color="#9aa3ad", width=0.6, zorder=2)
    bx.set_ylabel("new hotspots\nper 100 candidates", color=INK, fontsize=9)
    _style(bx)
    for axis in (ax, bx):
        for name, start in (("validation", "2018"), ("test", "2020")):
            xi = int(np.argmax(over_time["window"].str.startswith(start)))
            axis.axvline(xi - 0.5, color=MUTED, lw=1, ls=":", zorder=1)
            if axis is ax:
                axis.text(xi - 0.42, ax.get_ylim()[1] * 0.97, name, color=MUTED, fontsize=8, va="top")
    ax.text(-0.3, ax.get_ylim()[1] * 0.97, "training (in-sample)", color=MUTED, fontsize=8, va="top")
    bx.set_xticks(x, over_time["window"], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "drift_over_time.png", dpi=160)
    plt.close(fig)


def report(by_feature: pd.DataFrame, periods: pd.DataFrame, over_time: pd.DataFrame):
    def fmt(df):
        return df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
    drifted = by_feature[by_feature["status"] == "drifted"]
    lines = ["# DengueWatch drift analysis", "",
             "Reference: the 2014–17 new-hotspot candidate rows the frozen model was trained on. "
             "PSI < 0.10 stable, 0.10–0.25 watch, > 0.25 drifted. Season features are excluded: they change with the calendar by design.", "",
             "## By period", "", fmt(periods), "",
             "## By feature", "", fmt(by_feature), "",
             "## Half-year windows", "", fmt(over_time), "",
             "## Drifted features", "",
             ("None." if drifted.empty else "; ".join(f"{r.feature} in {r.period} (PSI {r.psi})" for r in drifted.itertuples()))]
    (OUT / "drift_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
