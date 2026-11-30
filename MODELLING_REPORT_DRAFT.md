# DengueWatch: Machine Learning Modelling

## 1. Prediction task

DengueWatch predicts whether a Singapore planning area will
have at least three dengue case locations in the following week.

The primary evaluation focuses on new hotspots. An area is
eligible when it has not been a hotspot during the previous
three consecutive observed calendar weeks.

The primary metric is average precision (PR-AUC), because
new hotspots are relatively rare.

## 2. Dataset and temporal splitting

The modelling dataset is split chronologically using target weeks:

- Training: 2014–2017.
- Validation: 2018–2019.
- Independent test: 2020, not yet evaluated.

The training dataset contains 2,813 observations, including
115 positive labels.

The validation dataset contains 1,940 observations,
including 102 positive labels across 83 target weeks.

Missing SGCharts weeks are treated as missing observations,
not as zero dengue activity.

## 3. Features and preprocessing

The frozen model uses 11 features:

- Current locality count: n_localities.
- Previous locality counts: cases_lag1 to cases_lag4.
- Historical hotspot indicators: hot_lag3 and hot_lag4.
- Geographical proximity: nearest_hot_km and hot_neighbours.
- Seasonal indicators: week_sin and week_cos.

Features are standardised using means and standard deviations
calculated exclusively from the training dataset.

The same transformations are applied to validation and
deployment inputs.

## 4. Models implemented

The following models were implemented from scratch using
Python and NumPy:

- Logistic Regression.
- Weighted Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.

A regression-tree implementation supports Gradient Boosting.

Scikit-learn was used only in a separate implementation
verification test file.

## 5. Hyperparameter tuning

Random Forest and Gradient Boosting were tuned using
two historical forward-chaining folds within 2014–2017.

Eight configurations were evaluated for each model.

The selected Random Forest configuration used:

- 30 estimators.
- Maximum tree depth of 3.
- Minimum leaf size of 10.
- Minimum split size of 20.
- Square-root feature sampling.
- Bootstrap sampling and random seed 42.

Its mean historical tuning PR-AUC was 0.1292.

The selected Gradient Boosting configuration used:

- 100 estimators.
- Learning rate 0.3.
- Maximum depth 1.
- Minimum split size 20.
- Minimum leaf size 10.

Its mean historical tuning PR-AUC was 0.1222.

Performance varied substantially across the two historical folds.

## 6. Validation performance

The following PR-AUC results were obtained on 2018–2019 data:

| Model | PR-AUC |
|---|---:|
| Original Random Forest | 0.1922 |
| Logistic Regression | 0.1919 |
| Tuned Random Forest | 0.1904 |
| Tuned Gradient Boosting | 0.1866 |
| Decision Tree | 0.1419 |
| Initial Gradient Boosting | 0.1405 |

The leading models achieved similar ranking performance.

## 7. Bootstrap uncertainty

Paired bootstrap comparisons resampled complete target weeks,
using 1,000 resamples and percentile 95% confidence intervals.

| Comparison | Difference | 95% CI |
|---|---:|---|
| Tuned RF minus LR | -0.0015 | [-0.0214, +0.0161] |
| Tuned GB minus LR | -0.0053 | [-0.0289, +0.0214] |
| Tuned GB minus tuned RF | -0.0038 | [-0.0280, +0.0249] |
| Tuned GB minus initial GB | +0.0460 | [+0.0283, +0.0766] |

Differences among the three leading models were inconclusive.

Tuned Gradient Boosting improved over its initial configuration
on the validation dataset.

These comparisons are exploratory because validation results
were examined repeatedly.

## 8. Operational alert policy

The frozen operational policy selects up to five eligible
planning areas per target week.

Areas are ranked by predicted hotspot probability.
Ties are resolved alphabetically by planning area.

For tuned Random Forest:

- Validation weeks: 83.
- Total alerts: 415.
- New hotspots detected: 64 of 102.
- Precision: 15.42%.
- Recall: 62.75%.
- F1: approximately 0.2476.

At ten alerts per week, tuned Random Forest detected
87 of 102 hotspots using 817 alerts.

Five alerts per week was selected as a modelling operating
budget, not a verified NEA investigation capacity.

## 9. Probability calibration

The observed new-hotspot rate was approximately 5.26%.

For tuned Random Forest:

- Mean predicted probability: 3.60%.
- Brier score: 0.04690.
- Log loss: 0.17917.

Tuned Random Forest had the lowest Brier score and log loss
among the three leading calibrated-diagnostics candidates.

However, its mean prediction was below the observed frequency,
indicating possible average underprediction.

No probability calibration transformation was fitted.

## 10. Final model selection

Tuned Random Forest was selected as the primary model.

Logistic Regression remains the reference model.

The selection considers ranking performance, operational
detection, probability accuracy, implementation verification
and historically selected hyperparameters.

The decision does not imply statistically established
superiority over the other leading models.

Model selection and the five-alert policy were frozen before
the independent 2020 evaluation.

## 11. Deployment readiness

The following artefacts were prepared:

- Custom models.py implementations.
- Saved tuned Random Forest model.
- Training preprocessing parameters.
- Feature-order metadata.
- Standalone inference.py.
- Deterministic weekly alert-ranking function.
- Member 3 inference handover documentation.

Fresh-process prediction and batch-inference checks passed.

The saved model reproduced all 1,940 validation predictions
exactly, and the weekly ranking interface reproduced
415 alerts and 64 true positives.

## 12. Limitations

- Limited historical training observations.
- Missing SGCharts weeks reduce usable data.
- New hotspots are relatively rare.
- Only two forward-chaining tuning folds were used.
- Models may perform differently across historical periods.
- The frozen model does not include weather, population
  or construction-context features.
- The dataset and modelling pipeline require continued
  assessment for temporal leakage and upstream data quality.
- Probability calibration remains imperfect.
- The Random Forest produces tied probability scores.
- Ten validation weeks had ties at the fifth-alert boundary.
- The alphabetical tie-breaking rule is operationally
  reproducible but not necessarily optimal.
- Repeated validation examination limits confirmatory claims.
- No independent 2020 test results are available yet.
- FastAPI and Docker integration remain to be verified.

## 13. Remaining work

1. Complete any required weather and area-context experiments
   without using the 2020 independent test for model selection.
2. Review project-wide data quality and temporal leakage.
3. Finalise the independent-test evaluation protocol.
4. Evaluate the frozen model on 2020 once.
5. Prepare final interpretation, failure analysis and presentation.


## 14. Comparison with simple forecasting baselines

Three simple forecasting baselines were evaluated on the
2018-2019 validation dataset:

1. Same as last week: current hotspot indicator.
2. Same week last year: historical hotspot indicator.
3. Any case last week: current dengue case-location count
   used as a continuous ranking score.

### 14.1 PR-AUC comparison

| Model | Observations | Positive labels | PR-AUC |
|---|---:|---:|---:|
| Same as last week | 1,940 | 102 | 0.0526 |
| Same week last year | 1,881 | 100 | 0.0630 |
| Any case last week | 1,940 | 102 | 0.1352 |
| Tuned RF (full validation) | 1,940 | 102 | 0.1904 |
| Tuned RF (matched last-year subset) | 1,881 | 100 | 0.1918 |

The strongest simple baseline was Any case last week.

Tuned Random Forest achieved higher PR-AUC than this
baseline on identical validation observations.

The last-year baseline had 59 unavailable scores,
concentrated in two 2018 target weeks. These scores
were excluded rather than imputed as zero.

### 14.2 Five-alert weekly comparison

| Model | Alerts | True positives | Precision | Recall |
|---|---:|---:|---:|---:|
| Same as last week | 415 | 37 | 0.0892 | 0.3627 |
| Any case last week | 415 | 58 | 0.1398 | 0.5686 |
| Tuned RF (full validation) | 415 | 64 | 0.1542 | 0.6275 |
| Same week last year | 405 | 39 | 0.0963 | 0.3900 |
| Tuned RF (matched subset) | 405 | 63 | 0.1556 | 0.6300 |

All methods used descending prediction scores and
alphabetical planning-area tie-breaking.

At five alerts per week, tuned Random Forest detected
six more hotspots than Any case last week using the
same 415 alerts.

On the restricted last-year subset, tuned Random
Forest detected 63 hotspots compared with 39 for
the last-year baseline, using 405 alerts each.

Because all evaluated areas were new-hotspot-eligible,
the current hotspot indicator was always zero.
The Same as last week baseline therefore produced
tied scores and relied on alphabetical tie-breaking.

### 14.3 Interpretation and limitations

The comparisons support additional predictive ranking
value from the machine learning model over the
simple forecasting rules on historical validation data.

However, these findings do not establish statistical
significance, future operational effectiveness or
cost savings.

The last-year comparison uses a smaller evaluation
subset, and should not be compared directly with
full-validation results.

The independent 2020 test remains unevaluated.

## 15. Temporal Integrity and Feature Provenance

### Historical data integrity

The modelling pipeline was audited for temporal leakage
using the 2014–2017 training and 2018–2019 validation
subsets.

The historical source contains 315 observed weeks across
35 planning areas, with 75 entirely missing calendar weeks.
No partially observed weeks or duplicate area-week records
were identified.

Missing calendar weeks must not be interpreted as weeks
with zero dengue activity.

### Feature verification

Independent comparisons against historical source records
confirmed:

- Four historical case-lag features: 19,012 matches.
- Two historical hotspot-lag features: 9,506 matches.
- Two geographical proximity features: 9,506 matches.
- Two seasonal features: 9,506 matches.

Total: 47,530 comparisons, with zero mismatches.

The seasonal features use the observation week's ISO
week number and an annual period of 365.2425 days.

The geographical features use hotspot information from
the observation week, not the following target week.

These checks support correct calendar alignment and
numerical consistency of the engineered features.

### Publication timing and operational limitation

The source dataset contains observation-week dates
but no publication or data-availability timestamps.

Consequently, the audit cannot establish whether the
complete observation-week hotspot information would
have been available before the following target week.

The reported evaluation should therefore be interpreted
as retrospective next-week hotspot prediction under
an assumed observation-week data-availability convention.

It does not establish a verified prospective warning
lead time or real-time operational readiness.

A production deployment would require documented source
publication schedules, an explicit forecast issuance time,
and point-in-time feature-availability checks.

### Remaining limitations

The audit does not independently establish the completeness
of each archived weekly snapshot, the historical availability
of all source information, or the correctness of every
upstream data-processing decision.

The independent 2020 test evaluation remains deferred
until the evaluation protocol has been finalised.

## 16. Independent 2020 Test Results

### Evaluation scope

The independent test covered 21 target weeks from
17 February to 6 July 2020.

The dataset contained 197 new-hotspot-eligible
area-week observations and 21 positive outcomes.

The tuned Random Forest and its five-alert weekly
policy were selected and frozen before independent
test evaluation.

No test-driven model tuning or feature selection
was performed.

### Independent-test performance

| Model | Rows | PR-AUC | Alerts | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned Random Forest | 197 | 0.272337 | 103 | 17 | 0.165049 | 0.809524 | 0.274194 |
| Any case last week | 197 | 0.216607 | 103 | 14 | 0.135922 | 0.666667 | 0.225806 |
| Same as last week | 197 | 0.106599 | 103 | 9 | 0.087379 | 0.428571 | 0.145161 |
| Same week last year | 140 | 0.114087 | 73 | 7 | 0.095890 | 0.437500 | 0.157303 |

The same-week-last-year baseline had 57 missing
scores and was evaluated on a reduced common subset
of 140 observations across 15 weeks.

### Paired bootstrap comparisons

Bootstrap resampling used 1,000 paired
whole-target-week resamples with seed 42 and
95% percentile confidence intervals.

| Comparison: RF minus baseline | PR-AUC difference | 95% CI |
|---|---:|---|
| Same as last week | +0.165738 | [0.076845, 0.341778] |
| Same week last year | +0.115410 | [0.040211, 0.274231] |
| Any case last week | +0.055730 | [-0.005812, 0.203438] |

Each comparison used matched observations.
The last-year comparison used 140 rows.

The improvement over the strongest simple baseline,
Any case last week, was not statistically conclusive:
its confidence interval includes zero.

### Operational alert performance

With up to five alerts per week, the tuned Random
Forest issued 103 alerts and detected 17 of the
21 actual new hotspots.

This corresponds to precision of 0.165049,
recall of 0.809524 and F1 of 0.274194.

At the same alert budget, Any case last week
detected 14 hotspots.

The tuned Random Forest therefore detected
three additional hotspots with the same
number of alerts.

For the matched last-year subset, Random Forest
detected 14 hotspots versus 7 for the baseline,
using 73 alerts each.

### Interpretation

The independent results provide evidence that
the frozen Random Forest retains predictive
ranking ability in the 2020 test period.

It outperformed the three simple baselines
in observed PR-AUC, but superiority over the
strongest baseline was not statistically established.

The independent-test positive prevalence was
21/197, approximately 10.66%, compared with
approximately 5.26% in validation. PR-AUC
comparisons across periods must therefore be
interpreted cautiously.

### Data and operational limitations

The independent source covers only 21 weeks
of 2020, not the full calendar year.

The small number of positive outcomes creates
substantial statistical uncertainty.

The historical and independent sources had three
locality-count discrepancies involving Kallang.
These did not affect hotspot labels. The
independent source took precedence within
its frozen coverage.

Source-publication timestamps were unavailable.
Therefore, operational forecast lead time
could not be verified.

The five-alert budget is a modelling assumption,
not a confirmed NEA investigation capacity.

The Logistic Regression reference was not
included in this independent-test comparison.

Weather, population and construction-context
feature experiments were not part of this
frozen model evaluation.

### Saved evidence

Results are saved in
results/independent_test/:

- test_model_performance.csv
- test_bootstrap_comparisons.csv
- test_matched_alert_comparisons.csv
- test_rf_predictions.csv

The pre-test evaluation protocol and source
precedence policy remain unchanged.
