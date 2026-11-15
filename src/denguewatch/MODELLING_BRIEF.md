# DengueWatch · Modelling brief (Member 2)

## Your task
Build and evaluate the forecasting models. 

**Question:** will planning area *X* be a dengue hotspot (3+ case locations) next week?
**Headline metric:** PR-AUC on **new hotspots** (areas with no hotspot in the previous 3 weeks).

## Provided
| File | Gives you |
|---|---|
| `02_modelling.ipynb` | Loads data, targets, distance features, the split, baselines, an `evaluate()` helper; TODO cells for your work |
| `simple_forecasts.py` | Targets (`y_next`, `new_eligible`) and the three simple forecasts to beat |
| `distance_features.py` | `nearest_hot_km`, `hot_neighbours` |
| `metrics.py` | PR-AUC, precision/recall/F-1, paired bootstrap (evaluation only, no models) |
| `geo_pipeline.py` | Boundaries and the area × week table |
| `area_week_sgcharts.csv`, `area_week_2020.csv` | The data (sent separately; put them next to the code) |

## Setup
1. Put all files, and the two CSVs, in one project folder. Open `02_modelling.ipynb` from there.
2. If the notebook sits elsewhere, set `PROJECT_FALLBACK` in its first cell to your project folder.
3. `pip install -r requirements.txt`, then **Kernel → Restart & Run All**: it should end at your TODO cells.

## Project Rules
1. **Models from scratch **, in your own `models.py`: logistic regression, decision tree, random forest, gradient boosting.
   Each with `fit(X, y)` and `predict_proba(X)` returning the probability of a hotspot.
2. scikit-learn is allowed **only in a separate test file** that checks your implementations give the same answers (Dr Pritee's instructions).
3. Consider split: train 2014–2017 · validate 2018–2019 · **test 2020 once, at the end**.
4. Features use data up to week *t* only; never shuffle rows; gap weeks are NaN, never 0.
5. Code in `.py` files; notebooks import and call.

## Things to decide (and report)
- **Gap weeks:** SGCharts has gaps (mainly 2014–2015). Lag features across a gap are NaN. Options: drop those rows, or carry the
  last value forward at most one week (features only, never targets). Report rows kept under each choice.
- **Class imbalance:** new hotspots are ~5% of rows. Class weights or similar.
- **Tuning:** forward-chaining folds inside 2014–2017 (train on earlier years, validate on the next); keep grids small.
- **Threshold** for yes/no predictions: chosen on validation only.

## What "good" looks like (validation 2018–2019, from earlier quick tests)
| Reference | New-hotspot PR-AUC |
|---|---|
| Base rate | ~0.05 |
| Best simple forecast ("any case last week") | 0.14 |
| Quick logistic regression, cases + distance | ~0.22 |

Beat these, and show it with `metrics.paired_bootstrap` (a gain whose 95% interval is above zero).

## Deliverables
`models.py` · a test file comparing your models with scikit-learn · a validation results table · the chosen model and a
`predict(df)` function for Member 3 · the report section on methods, tuning and results.
