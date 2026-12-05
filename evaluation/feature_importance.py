"""
Permutation importance of the frozen Tuned Random Forest on the 2018-2019 validation rows.

For each feature, shuffle its values 20 times (seed 42) and record the fall in PR-AUC.
Run from the repo root after `python check_handover.py` (needs results/predictions_val.csv for labels):

    python feature_importance.py            -> prints the table, writes results/feature_importance.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from modelling.inference import ARTIFACT_DIR, predict, prepare_features
from modelling.metrics import average_precision

ROOT = Path(__file__).resolve().parent.parent


def main(repeats: int = 20, seed: int = 42) -> pd.DataFrame:
    data = pd.concat(
        [
            pd.read_csv(ROOT / "data" / f)
            for f in ("area_week_sgcharts.csv", "area_week_2020.csv")
        ]
    )
    data["planning_area"] = data["planning_area"].str.strip().str.upper()
    data["week_start"] = pd.to_datetime(data["week_start"])
    data = data.drop_duplicates(["planning_area", "week_start"], keep="last")[
        ["planning_area", "week_start", "n_localities"]
    ]

    feats = prepare_features(
        data, latest_only=False, eligible_only=True, drop_incomplete=True
    )
    feats["target_week"] = pd.to_datetime(feats["target_week"])
    labels = pd.read_csv(
        ROOT / "results" / "predictions_val.csv", parse_dates=["target_week"]
    )
    val = feats.merge(
        labels[["planning_area", "target_week", "y_next"]],
        on=["planning_area", "target_week"],
    )
    y = val["y_next"].to_numpy(int)
    base = average_precision(y, predict(val))

    names = json.loads((ARTIFACT_DIR / "model_metadata.json").read_text())[
        "feature_names"
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for col in names:
        drops = []
        for _ in range(repeats):
            shuffled = val.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            drops.append(base - average_precision(y, predict(shuffled)))
        rows.append(
            {
                "feature": col,
                "pr_auc_drop_mean": np.mean(drops),
                "pr_auc_drop_sd": np.std(drops),
            }
        )
    out = pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=False)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "feature_importance.csv", index=False)
    print(f"Validation rows {len(val)}, new hotspots {y.sum()}, PR-AUC {base:.4f}")
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
