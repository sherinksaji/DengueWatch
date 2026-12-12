# DengueWatch: forecasting new dengue hotspots in Singapore

**SUTD 61.501 Production-Ready Machine Learning · AI for Social Good · December 2026**

**Group 9 Team Members: Jenny Lam · Ronald Lee · Sherin Saji · Prem Chandran · Tan Seow Ching**

Each week, DengueWatch ranks Singapore's 35 residential planning areas by their risk of becoming a **new** dengue hotspot next week (3 or more case locations, after three quiet weeks), so that a fixed budget of **5 inspection alerts a week** goes where it is most likely to matter.

📄 **Report:** submitted separately to the course · **Live dashboard:** [AWS deployment](http://denguewatch-dev.eba-bga2gtar.ap-southeast-1.elasticbeanstalk.com/) · 💾 **Data:** in this repository; see [`data/README.md`](data/README.md)

\---

## Results at a glance

||Validation 2018–19|Test 2020 (run once, model frozen)|
|-|-|-|
|New hotspots caught with 5 alerts a week|**64 of 102**|**17 of 21**|
|Best simple rule ("any case last week")|58 of 102|14 of 21|
|PR-AUC, model vs rule|0.190 vs 0.135|0.272 vs 0.217 (the 95% interval of the gain includes 0)|

* Random forest, gradient boosting and logistic regression were statistically tied on validation; the features and the task framing mattered more than the algorithm.
* Bias audit: no region, past-burden group or estate type with 20 or more hotspots falls more than 10 points below overall recall.
* The share of candidates that become hotspots is about twice as high in 2020 as in validation, so PR-AUC is not comparable across the two periods.

## How it works

```
raw listings ──► data\_engineering/ ──► data/area\_week\_\*.csv ──► 11 features ──► modelling/ (from-scratch NumPy models)
                                                                                     │
                                                                           frozen model in artifacts/
                                                                                     │
                        frontend/ (Streamlit) ◄─────api/ (FastAPI)  ◄────────────────┼──► evaluation/ (validation, drift, monitoring)
                                                                                     └──► fairness/ (bias audit)
```

1. **Data engineering** (`data_engineering/`): places each listed case location in its URA planning area, counts locations per area per week, and labels hotspots.
2. **Features** (`data_engineering/features.py`): 11 inputs built the same way for training and serving: this week's and the last four weeks' case locations, hotspot status 3 and 4 weeks ago, distance to the nearest hotspot, number of hot neighbouring areas, and time of year.
3. **Modelling** (`modelling/`): logistic regression, weighted logistic regression, a decision tree, a random forest and gradient boosting, all written from scratch in NumPy. Trained on 2014–17, compared on 2018–19, and the chosen random forest frozen in `artifacts/` before a single run on 2020.
4. **Serving** (`api/`): a FastAPI service that returns the week's top-5 alerts, packaged with Docker.
5. **Evaluation and monitoring** (`evaluation/`, `drift_analysis.py`): reproduces the frozen model's validation results and measures drift against 2014–17.
6. **Fairness** (`fairness/`): bias audit of recall by URA region, past dengue burden and HDB estate type.
7. **Frontend** See frontend read me:  https://github.com/sherinksaji/DengueWatch/tree/main/front-end 

## Quick start

Python 3.10 or later. Run all commands from the repository root. Seed 42 is used throughout; a laptop CPU is enough.

```bash
git clone https://github.com/sherinksaji/DengueWatch.git
cd DengueWatch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install pytest
python -m pytest -q tests          # data, features, models, API, bias audit (see Tests below)
```

**Walk through the data pipeline:** open `data_engineering/01_data_engineering_pipeline.ipynb` and *Run All*. It rebuilds both area-week tables from the raw files, checks them against the saved tables, rebuilds the 11 features and confirms they match the frozen model.

**Reproduce the modelling results:** open `modelling/02_modelling_updated.ipynb` and *Run All*. It trains the five from-scratch models on 2014–17, compares them on 2018–19, saves the frozen model to `artifacts/`, and runs the single 2020 test. 
The notebook was developed in Google Colab; URL: https://drive.google.com/drive/folders/1sxq0tMLl-qkQabVwuWijMLiZcnapZNti?usp=drive_link

**Rebuild the area-week tables from the command line:**

```bash
python data_engineering/geo_pipeline.py --localities data_engineering/data/sgcharts_weekly.csv --out results/maps
python data_engineering/geo_pipeline.py --localities data_engineering/data/huang2020_for_pipeline.csv --out results/maps_2020
# copy each results/.../area_week.csv to data/area_week_sgcharts.csv and data/area_week_2020.csv
```

**Run the API:**
```

```bash
cd api
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# then open http://localhost:8000/docs, or:
curl "http://localhost:8000/predict?target_week=2020-03-23"
```

Without Docker: `python -m uvicorn api.main:app --port 8000`.

|Endpoint|Returns|
|-|-|
|`/health`|Service status|
|`/predict?target\_week=YYYY-MM-DD`|For that week (a Monday): a risk score for every new-hotspot candidate, the top-5 alerts (highest score first, ties alphabetical), and the reason each other area was not scored|
|`/docs`|Interactive API documentation|

**Bias audit:** open `fairness/02\_bias\_audit.ipynb` and *Run All*.

**Dashboard** (Prem Chandran):

1. Start the API:
   ```bash
   cd api
   python -m uvicorn api.main:app --port 8000
   ```
2. In a second terminal, start the dashboard:
   ```bash
   streamlit run front-end/app.py
   ```
3. Open http://localhost:8501 and pick a Monday between 23 Mar and 13 Jul 2020.

**Deployed website** 
1. Visit the link below to the AWS Elastic Beanstalk deployed website
   
   http://denguewatch-dev.eba-bga2gtar.ap-southeast-1.elasticbeanstalk.com/ 
   
## Tests

`python -m pytest -q tests` runs the test suite in `tests/`; CI runs it on every push and pull request. The 17 bias-audit tests in `fairness/` are run separately with `python -m pytest fairness/test_bias_audit.py`.
|File|What it checks|
|-|-|
|`test\_data\_engineering.py`|The data files: columns and no missing values, exactly 35 clean planning-area names, one row per area per week, Monday week starts, counts in range, hotspot = 1 exactly when there are 3 or more locations, the date range and enough weeks in each split, missing weeks kept missing (not zero), the two tables agreeing where they overlap, and `regions.csv`, `estate\_groups.csv` and the boundary file covering the same 35 areas|
|`test\_features.py`|The features, mostly on small hand-made tables where the right answer is known: the hotspot threshold, the target and new-hotspot eligibility, lags following calendar weeks, season values, the distance and hot-neighbour features (50 m rule), no label or future data leaking into features, training and serving building identical features, and the rebuilt training features and validation rows matching the frozen model|
|`test\_models\_reference.py`|Each from-scratch NumPy model (logistic regression, weighted logistic regression, decision and regression trees, random forest, gradient boosting) gives the same results as scikit-learn|
|`test\_models.py`|Unit tests for the from-scratch models on a small, clearly separable example: every classifier returns valid probabilities; logistic regression learns the data and its loss falls; known Gini values; the tree splits correctly; the random forest is reproducible with the same seed and averages its trees; gradient boosting reduces training loss; bad inputs (one class only, missing values, an unknown class weight) and predicting before fitting are rejected|
|`test\_models\_extended.py`|Edge cases for the models: invalid settings and training or prediction data (wrong shapes, NaN or infinite values, labels other than 0 and 1) are rejected; trees stop splitting at their depth and size limits; feature sampling (`sqrt`, `log2`, counts, fractions) picks the right number of features; gradient boosting stops when it no longer improves; and the regression tree, random forest and gradient boosting agree with scikit-learn on a small example|
|`test\_sklearn\_comparison.py`|The from-scratch decision tree gives the same probabilities as scikit-learn's, and the from-scratch logistic regression classifies the same way as scikit-learn's (scikit-learn is used only in tests, never in the models)|
|`test\_bias\_comparison.py`|The bias audit and its model-vs-rule comparison: estate labels are read correctly; the rule picks five areas a week, ties broken alphabetically, and a missing previous week is an error rather than zero; and on the real validation data, all 1,940 rows and 83 weeks carry through unchanged, the rule's picks match an independent sort, the totals are 102 new hotspots, 64 caught by the model, 58 by the rule and 28 missed by both, the 9 mainly private areas are as expected, and North-East is flagged as more than 10 points below overall recall (11 hotspots, 4 caught by each)|
|`test\_api.py`|The API: `/health` responds; `/predict` returns a complete, consistent response with correct alert reasons; it reproduces the frozen model's validation and 2020 test predictions; bad inputs are rejected; a week without enough history is explained|
| `test_frontend.py` | The Forecast page, with the API replaced by a fake answer: it shows the forecast week and the top-5 alerts in rank order, offers the 17 weeks the model can forecast, asks the API for the week chosen, shows a clear message if the API is down or rejects the week, and reads the API address from `DENGUEWATCH_API_URL` |
| `test_frontend_pages.py` | The Hotspot map and Fairness audit pages: the map offers every 2020 week, its numbers and hotspot list match `data/area_week_2020.csv`, and every area is on the map; the audit page shows 102 new hotspots, 64 caught by the model, 58 by the rule and 28 missed by both, can be grouped three ways, flags North-East and the small groups, and shows an error message if the audit fails |
| `fairness/test_bias_audit.py` | The bias audit pipeline (17 tests): region and estate labels are cleaned and misspellings flagged; corrupted history (duplicate weeks, non-Monday dates, negative or fractional counts) is rejected; burden uses only observed weeks; missing weeks stay Unknown; group metrics match hand calculations, and recall is reported as undefined for groups with no hotspots |

## CI/CD

GitHub Actions (`.github/workflows/`) runs on every push and pull request:

|Job|What it does|
|-|-|
|Run Test Suite|Runs the pytest suite|
|Docker Build and Integration Tests|Builds the Docker image and runs the integration tests|
|Deploy to AWS Elastic Beanstalk|On merge to `main`, deploys the API|

## Repository layout

```
├── .github/workflows/   CI/CD: tests, Docker build and integration tests, deployment
├── api/                 FastAPI service
├── artifacts/           frozen random forest, preprocessing statistics, metadata
├── data/                area-week tables, planning-area boundaries, region and estate lookups (see data/README.md)
├── data\_engineering/    data pipeline and features 
│   ├── data/            raw source files: SGCharts listings, Huang et al.'s 2020 file, feature\_config.json
│   ├── 01\_data\_engineering\_pipeline.ipynb   step-by-step walkthrough with results
│   ├── geo\_pipeline.py        case locations → planning areas → area-week table, maps
│   ├── simple\_forecasts.py    hotspot labels, new-hotspot candidates, target, simple baselines
│   ├── distance\_features.py   distance to nearest hotspot, hot neighbours (50 m touch rule)
│   ├── features.py            the 11 model features, one copy for training and serving
│   └── report\_figures.py      figures for the report
├── evaluation/          frozen-model validation (evaluation.py) and evaluation scripts
├── fairness/            bias audit, with its own data copies and notebook
├── frontend/            frontend of app built using streamlit
├── modelling/           from-scratch models, tuning, validation, 2020 test 
├── results/             tables and figures produced by the code
├── tests/               pytest suite run by CI (see Tests)
├── drift\_analysis.py    input, score and label drift against 2014–17
├── Dockerfile, start.sh API container
└── requirements.txt
```

## Data

All data used is public:

* NEA dengue-cluster listings, as archived by SGCharts: [https://outbreak.sgcharts.com/](https://outbreak.sgcharts.com/)
* Huang et al. (2026), 2020 point-level cases: [https://github.com/lphuang2022/dengue-hotspot-forecasting-and-spreading-network-recognition](https://github.com/lphuang2022/dengue-hotspot-forecasting-and-spreading-network-recognition)
* URA Master Plan 2019 planning-area boundaries, via [data.gov.sg](https://data.gov.sg)

Details, columns, rules applied and rebuild steps: [`data/README.md`](data/README.md).

## Team

|Member|Role|
|-|-|
|Jenny Lam|Project proposal; data engineering and geospatial pipeline; hotspot labels, targets and simple baselines (`simple\_forecasts.py`); features; evaluation, drift analysis and input data for the bias audit; report integration|
|Ronald Lee|Modelling: from-scratch models, tuning, validation, frozen model, 2020 test|
|Sherin Saji|API, Docker, CI/CD, AWS deployment; repository structure and code checking|
|Prem Chandran|Streamlit dashboard and presentation slides|
|Tan Seow Ching|Bias audit (`fairness/`)|

## Use of AI

Parts of the code and documentation were developed with the help of AI assistants (Claude, ChatGPT), directed and reviewed by the team member responsible.

## Limitations

The data ends in November 2020 and has no publication timestamps, so results are retrospective. The 2020 test has only 21 new hotspots. The five-alert budget is a modelling assumption, not an NEA figure. Scores rank areas; they are not calibrated probabilities.

