# DengueWatch: bias audit

**Forecasts:** Model predictions supplied by the team
**Evaluation target weeks:** 2018-01-01 to 2019-12-31
**Scope:** all; **evaluated area-weeks:** 1,940.
**Historical burden window:** 2014-01-01 to 2017-12-25, frozen before the forecasts.
**Hotspot definition:** at least 3 affected localities in a planning area in a week.

## Group results

An empty rate means it is mathematically undefined.

### URA region

| Group | Area-weeks | Actual hotspots | Recall | Missed-hotspot rate | False-alarm rate | Precision | PR-AUC (AP) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Central | 1104 | 43 | 67.4% | 32.6% | 16.4% | 14.3% | 16.2% | — |
| East | 165 | 14 | 57.1% | 42.9% | 24.5% | 17.8% | 27.0% | positives<20 |
| North | 120 | 11 | 63.6% | 36.4% | 24.8% | 20.6% | 36.8% | positives<20 |
| North-East | 248 | 11 | 36.4% | 63.6% | 17.3% | 8.9% | 13.8% | positives<20 |
| West | 303 | 23 | 69.6% | 30.4% | 25.7% | 18.2% | 24.6% | — |

Missed-hotspot rate span: **33.2 percentage points**, from West to North-East; Unknown is excluded.

### Historical dengue burden

| Group | Area-weeks | Actual hotspots | Recall | Missed-hotspot rate | False-alarm rate | Precision | PR-AUC (AP) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| High | 467 | 45 | 60.0% | 40.0% | 30.3% | 17.4% | 21.7% | — |
| Low | 874 | 18 | 50.0% | 50.0% | 11.4% | 8.4% | 11.6% | positives<20 |
| Medium | 599 | 39 | 71.8% | 28.2% | 22.3% | 18.3% | 23.0% | — |

Missed-hotspot rate span: **21.8 percentage points**, from Medium to Low; Unknown is excluded.

### HDB estate classification

| Group | Area-weeks | Actual hotspots | Recall | Missed-hotspot rate | False-alarm rate | Precision | PR-AUC (AP) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mainly private | 672 | 12 | 66.7% | 33.3% | 13.0% | 8.5% | 14.8% | positives<20 |
| Mature | 747 | 54 | 63.0% | 37.0% | 20.2% | 19.5% | 21.5% | — |
| Non-mature | 521 | 36 | 61.1% | 38.9% | 25.8% | 15.0% | 21.5% | — |

Missed-hotspot rate span: **5.6 percentage points**, from Mainly private to Non-mature; Unknown is excluded.

## How to read these results

- Recall = TP / (TP + FN): share of actual hotspots detected. A low recall means more hotspots were missed.
- Missed-hotspot rate (false-negative rate) = FN / (TP + FN) = 1 − recall, when hotspots exist.
- False-alarm rate (FPR) = FP / (FP + TN): share of actual non-hotspots incorrectly flagged.
- Precision = TP / (TP + FP): share of alerts that were actual hotspots. PR-AUC is average precision, based on ranking scores.
- A span compares the highest and lowest defined group rates; it is descriptive and is not a fairness verdict or proof of causation.
- Group proportions are over area-weeks, not people or dengue cases. Groups may have different baseline hotspot rates.
- Historical burden is the fraction of observed training-period weeks with a hotspot. Missing weeks are excluded, not treated as zero. The one-third/two-third cutoffs are computed across eligible areas, and ties stay together.
- Week-resampling 95% intervals in the CSV keep all areas in the same week together; they assume weeks are exchangeable and do not fully account for time dependence or uncertainty from sampling areas. Intervals do not directly test a between-group difference.
- Small-group/zero-denominator flags are shown in the table. Unknown HDB labels are not interpreted as a mature/non-mature comparison.
- This audit does not establish why differences occur, measure unreported dengue, or measure individual fairness.

## Coverage and limitations

- Rows outside the target period: 0. Rows within the period excluded: 0 (0 missing required inputs; 0 known ineligible; 0 unknown eligibility).
- Evaluated rows with unknown region: 0; unknown historical burden: 0; unknown HDB classification: 0.
- Target labels checked against the supplied area-week table: 1,940; no matching observed locality count: 0.
- Forecast timing: No issue date supplied: target_week minus 7 days assumed. The audit cannot independently establish when the underlying observations became available.
- Review the group lookup and source data, including geographic overlap, missing weeks, reporting and surveillance practices, and changes over time before making claims.
- Model alerts use the supplied binary prediction column; no score threshold was applied. This program cannot verify how the model was trained.
