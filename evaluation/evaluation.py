"""
Check Member 2's frozen model against our feature code, reproduce his validation results, and write
the validation predictions the bias audit needs.

  python check_handover.py --artifacts artifacts --areas data/raw/planning_areas.geojson

Needs, in the code folder: Member 2's inference.py and models.py, and his artifacts/ folder.

1. Fingerprint. The model standardises inputs with the training means and standard deviations saved
   in preprocessing.npz. We rebuild the training rows (target weeks 2014-2017, new-eligible, every
   feature present) with features.py and compare. A match on every feature means we build exactly
   the inputs he trained on. The handover does not say how week_sin / week_cos were made, so each
   candidate definition is tried; the one that matches is saved to feature_config.json.
2. Validation, 2018-2019, new-eligible rows: row count, new hotspots, PR-AUC and the 5-alerts-a-week
   result, next to the handover's figures; plus the "any case last week" baseline on the same rows and
   a paired bootstrap of the PR-AUC gain (does the model really beat the baseline?).
3. results/predictions_val.csv (planning_area, target_week, y_next, prob, flag) for the bias audit (copy it to fairness/data/).
   2020 is NOT scored: the test year stays untouched until the final evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data_engineering.features as fx
import evaluation.serve_batch as sb
from modelling.metrics import average_precision, paired_bootstrap
import data_engineering.geo_pipeline as gp
from modelling import inference

HANDOVER = {
    "rows": 1940,
    "new_hotspots": 102,
    "pr_auc": 0.190419,
    "weeks": 83,
    "alerts": 415,
    "caught": 64,
}
TOL = 1e-4


def fingerprint(t: pd.DataFrame, feats, mean, std) -> pd.DataFrame:
    tr = sb.training_rows(t, feats, eligible_only=True)
    X = tr[feats].to_numpy(float)
    std0, std1 = X.std(axis=0, ddof=0), X.std(axis=0, ddof=1)
    use = std1 if np.abs(std1 - std).max() < np.abs(std0 - std).max() else std0
    return pd.DataFrame(
        {
            "feature": feats,
            "ours_mean": X.mean(axis=0),
            "saved_mean": mean,
            "ours_std": use,
            "saved_std": std,
            "rows": len(tr),
        }
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument(
        "--table",
        nargs="+",
        default=["data/area_week_sgcharts.csv", "data/area_week_2020.csv"],
    )
    ap.add_argument("--areas", default="data/raw/planning_areas.geojson")
    ap.add_argument("--out", default="results")
    args, _ = ap.parse_known_args()

    # Member 2's file

    art_dir = Path(args.artifacts)
    meta = json.loads((art_dir / "model_metadata.json").read_text())
    feats, budget = meta["feature_names"], int(meta.get("weekly_alert_budget", 5))
    with np.load(art_dir / "preprocessing.npz") as d:
        mean, std = d["mean"].copy(), d["std"].copy()

    areas = gp.residential_only(gp.load_planning_areas(args.areas))
    table = fx.load_table(args.table)
    table = table[table["planning_area"].isin(set(areas["planning_area"]))]
    t = fx.build_features(table, areas)

    # ---- 1. fingerprint
    print("1. Do our features match the ones the model was trained on?")
    results = {}
    for basis in fx.WEEK_BASES:
        fp = fingerprint(fx.add_season(t.copy(), basis), feats, mean, std)
        fp["diff"] = np.maximum(
            (fp["ours_mean"] - fp["saved_mean"]).abs(),
            (fp["ours_std"] - fp["saved_std"]).abs(),
        )
        results[basis] = fp
    season = ["week_sin", "week_cos"]
    any_fp = next(iter(results.values()))
    other = any_fp[~any_fp["feature"].isin(season)]
    print(f"   training rows rebuilt: {int(any_fp['rows'].iloc[0]):,}")
    print(
        other[
            ["feature", "ours_mean", "saved_mean", "ours_std", "saved_std", "diff"]
        ].to_string(index=False, float_format="{:.4f}".format)
    )
    others_ok = bool((other["diff"] < TOL).all())
    score = {
        b: float(fp.loc[fp["feature"].isin(season), "diff"].max())
        for b, fp in results.items()
    }
    best = min(score, key=score.get)
    print(
        "\n   week_sin / week_cos candidates (largest difference from the saved values):"
    )
    for b, v in sorted(score.items(), key=lambda kv: kv[1]):
        print(f"     {b:22s} {v:.5f} {'MATCH' if v < TOL else ''}")
    season_ok = score[best] < TOL
    if others_ok and season_ok:
        fx.CONFIG.write_text(
            json.dumps({"week_basis": best, "checked_against": str(art_dir)}, indent=2)
        )
        print(
            f"\n   ✓ All 11 features match. Season definition '{best}' saved to {fx.CONFIG.name}."
        )
    else:
        bad = list(other.loc[other["diff"] >= TOL, "feature"]) + (
            [] if season_ok else season
        )
        print(
            f"\n   ✗ Mismatch in: {', '.join(bad)}. Our features differ from Member 2's, so the model would "
            "get different inputs than in training. Ask him for the exact code that builds these "
            "columns (and how gap weeks were handled) before using the model. Continuing with "
            f"'{best}' so you can see the effect."
        )
    t = fx.add_season(t, best)

    # ---- 2. validation
    val = t[
        t["target_week"].dt.year.between(2018, 2019)
        & t["y_next"].notna()
        & t["new_eligible"]
    ]
    val = val.dropna(subset=feats).copy()
    val["prob"] = inference.predict(val, art_dir)
    alerts = inference.rank_weekly_alerts(
        val[["planning_area", "target_week", "new_eligible"]].assign(
            predicted_probability=val["prob"]
        ),
        budget,
    )
    val["flag"] = val.set_index(["planning_area", "target_week"]).index.isin(
        alerts.set_index(["planning_area", "target_week"]).index
    )
    base_flag = np.zeros(len(val), bool)
    for _, g in val.groupby("target_week"):
        top = g.sort_values(
            ["n_localities", "planning_area"], ascending=[False, True], kind="mergesort"
        ).head(budget)
        base_flag[val.index.get_indexer(top.index)] = True

    y = val["y_next"].to_numpy()
    ours = {
        "rows": len(val),
        "new_hotspots": int(y.sum()),
        "pr_auc": average_precision(y, val["prob"]),
        "weeks": val["target_week"].nunique(),
        "alerts": int(val["flag"].sum()),
        "caught": int((val["flag"] & (y == 1)).sum()),
    }
    print("\n2. Validation 2018-2019, new-eligible rows: reproduced vs handover")
    for k, v in ours.items():
        h = HANDOVER[k]
        same = abs(v - h) < 5e-4 if isinstance(h, float) else v == h
        print(
            f"   {k:13s} {v:>10.4f} {h:>10.4f}  {'✓' if same else '✗'}"
            if isinstance(h, float)
            else f"   {k:13s} {v:>10,} {h:>10,}  {'✓' if same else '✗'}"
        )
    p, r = ours["caught"] / max(ours["alerts"], 1), ours["caught"] / max(
        ours["new_hotspots"], 1
    )
    bc = int((base_flag & (y == 1)).sum())
    print(f"   alerts: precision {p:.1%}, recall {r:.1%}   (base rate {y.mean():.1%})")
    print(
        f"   baseline 'any case last week', top {budget}: PR-AUC {average_precision(y, val['n_localities']):.4f}, "
        f"caught {bc} of {int(base_flag.sum())} alerts (precision {bc / max(base_flag.sum(), 1):.1%}, "
        f"recall {bc / max(y.sum(), 1):.1%})"
    )
    pb = paired_bootstrap(y, val["prob"], val["n_localities"], val["target_week"])
    print(
        f"   PR-AUC gain over the baseline: {pb['diff']:+.4f}, 95% interval [{pb['ci_low']:+.4f}, "
        f"{pb['ci_high']:+.4f}] -> {'real gain' if pb['significant'] else 'NOT shown to be better (interval includes 0)'}"
    )

    # ---- 3. predictions for the bias audit
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val[["planning_area", "target_week", "y_next", "prob", "flag"]].assign(
        flag=lambda d: d["flag"].astype(int)
    ).to_csv(out / "predictions_val.csv", index=False)
    print(
        f"\n3. Saved {out / 'predictions_val.csv'} for the bias audit "
        "(the bias audit in fairness/ reads a copy of it). 2020 not scored."
    )


if __name__ == "__main__":
    main()
