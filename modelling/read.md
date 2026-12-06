# DengueWatch: ML Modelling

## 1. Overview

This component contains the machine learning implementations for dengue hotspot forecasting, developed from scratch using NumPy.

Implemented models:

- Logistic Regression
- Weighted Logistic Regression
- Decision Tree
- Random Forest
- Regression Tree
- Gradient Boosting

## 2. Install Dependencies

Execute the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -r modelling/requirements-test.txt
python -m pip install pytest-cov pylint
```

## 3. Run the Modelling Notebook

Open the following notebook using Google Colab or Jupyter Notebook:

```text
modelling/02_modelling_updated.ipynb
```

The notebook requires the following supporting modules and datasets:

- geo_pipeline.py
- simple_forecasts.py
- distance_features.py
- metrics.py
- data/area_week_sgcharts.csv
- data/area_week_2020.csv

The notebook also uses planning-area boundaries and saved model artefacts.

Configure the project directory and Python import paths according to the final integrated repository structure before executing the notebook.

Full notebook execution under the new repository structure remains pending team integration.

## 4. Run Unit Tests

From the repository root, execute:

```bash
python -m pytest tests/ -o pythonpath=modelling -v
```

## 5. Run Tests with Code Coverage

```bash
python -m pytest tests/ -o pythonpath=modelling --cov=models --cov-report=term-missing -v
```

The pythonpath option allows pytest to locate models.py inside the modelling folder.

## 6. Run Pylint

```bash
python -m pylint modelling/models.py
```

## 7. Verify Gitignore Rules

From a local Git repository, execute:

```bash
git check-ignore -v modelling/__pycache__/models.pyc
git check-ignore -v modelling/data/raw/sample.csv
git check-ignore -v modelling/data/processed/sample.csv
git check-ignore -v modelling/model.pkl
git check-ignore -v modelling/.env
git check-ignore -v .pytest_cache/example
git check-ignore -v .coverage
```

These commands should display the matching ignore rules.

Important source code and test files should not be ignored:

```bash
git check-ignore -v modelling/models.py
git check-ignore -v tests/test_models.py
```

No output is expected for these two commands when checking untracked paths in a clean temporary repository.

## 8. Verified Testing Results

| Metric | Result |
|---|---|
| Testing framework | pytest |
| Total test cases | 92 |
| Tests passed | 92 |
| Tests failed | 0 |
| Statement coverage | 98% |
| Executable statements covered | 495/505 |
| Test execution time | 3.75 seconds |
| Testing environment | Google Colab |
| Python version | 3.13.18 |
| Previous Pylint score | 8.90/10 |
| Gitignore verification | 15/15 checks passed |

The unit tests and gitignore rules were successfully verified using the reorganised repository downloaded from GitHub.

## 9. Limitations

- Statement coverage applies to the modelling module and does not represent branch coverage or coverage of the entire application.
- Full notebook execution requires the supporting files from other project components.
- GitHub Actions integration remains subject to team verification.
- Pylint reports convention, warning and refactoring messages, although no errors or fatal errors were reported in the previous analysis.
- The modelling notebook (02_modelling_updated.ipynb) was developed in Google Colab and contains file paths referencing the author's Google Drive, which may require adjustment when executed in a different environment. To facilitate reproducibility and independent testing, users can access the supporting datasets and files via the Google Drive folder and update the file paths accordingly. The URL is: https://drive.google.com/drive/folders/1sxq0tMLl-qkQabVwuWijMLiZcnapZNti?usp=drive_link
