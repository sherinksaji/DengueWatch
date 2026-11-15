# DengueWatch: Model Inference Handover

## 1. Overview

Primary model: Tuned Random Forest (custom Python/NumPy implementation).

Task: Predict whether a Singapore planning area will have
at least three dengue case locations in the following week.

Operational focus: New hotspots, with no hotspot in the
previous three observed calendar weeks.

Frozen weekly alert budget: Up to five eligible areas per target week.

## 2. Required files

- `models.py`: Custom Random Forest and Decision Tree implementations.
- `inference.py`: Standalone probability prediction and alert ranking.
- `artifacts/tuned_random_forest.pkl`: Trained model.
- `artifacts/preprocessing.npz`: Training means and standard deviations.
- `artifacts/model_metadata.json`: Feature order and metadata.
- `results/model_selection/final_model_selection.json`
- `results/model_selection/operational_alert_policy.json`

Keep the `artifacts` directory beside `inference.py`.

Only load the pickle file from a trusted source.

## 3. Required input features

The input must be a pandas DataFrame containing:

1. n_localities
2. cases_lag1
3. cases_lag2
4. cases_lag3
5. cases_lag4
6. hot_lag3
7. hot_lag4
8. nearest_hot_km
9. hot_neighbours
10. week_sin
11. week_cos

All feature values must be numerical and finite.

The caller must construct these features using information
available by the prediction week. Missing historical weeks
must not be silently replaced with zero.

## 4. Probability prediction

```python
from inference import predict

probabilities = predict(feature_dataframe)
```

The function:

1. Loads the saved model and preprocessing parameters.
2. Selects the required features in the saved order.
3. Applies training-time standardisation.
4. Returns one hotspot probability per input row.

## 5. Weekly alert ranking

Prepare a DataFrame containing:

- planning_area
- target_week
- new_eligible
- predicted_probability

Example:

```python
from inference import predict, rank_weekly_alerts

data = feature_dataframe.copy()
data["predicted_probability"] = predict(data)

alerts = rank_weekly_alerts(data, budget=5)
```

The ranking function:

1. Keeps only records where `new_eligible` is True.
2. Ranks probabilities from highest to lowest.
3. Breaks ties alphabetically by planning area.
4. Selects up to five areas separately for each target week.
5. Returns consecutive `alert_rank` values.

The upstream pipeline must calculate `new_eligible`
using the previous three consecutive observed weeks.

Do not use future hotspot outcomes when constructing inputs.

## 6. Validation results

Validation period: 2018–2019.

Eligible observations: 1,940.
Actual new hotspots: 102.
PR-AUC (average precision): approximately 0.1904.

At five alerts per week:

- Validation weeks: 83
- Alerts generated: 415
- New hotspots detected: 64
- Precision: 15.42%
- Recall: 62.75%

The independently held-out 2020 dataset has not been evaluated.

## 7. Verification performed

- Custom model implementation checks completed.
- Saved model restored successfully.
- Fresh-process inference passed.
- Fresh-process batch inference passed.
- All 1,940 validation predictions reproduced exactly.
- Weekly alert totals and detection counts reproduced.
- Alert eligibility, ranking and duplicate checks passed.

## 8. Important limitations

- The model uses 11 historical and geographical features.
- Weather and population-context experiments are not included
  in this frozen model.
- Feature construction and eligibility checks remain upstream.
- Missing observations must not be treated as zero.
- Probability estimates are not externally calibrated.
- The model can produce tied probabilities.
- Ten of 83 validation weeks had ties at the fifth-alert boundary.
- The alphabetical tie-breaking policy is deterministic,
  not necessarily epidemiologically optimal.
- The selection is based on validation evidence; differences
  between leading models were not statistically conclusive.
- The 2020 independent test must remain untouched until
  the final evaluation protocol is frozen.
- FastAPI and Docker integration have not yet been verified.
- Pickle files must only be loaded from trusted sources.
- Deployment should use a compatible version of `models.py`.
