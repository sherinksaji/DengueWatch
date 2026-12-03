# DengueWatch: pytest starter suite

Place the `tests/` folder and `requirements-test.txt` next to your existing `models.py`.

Install:

```bash
python -m pip install -r requirements-test.txt
```

Run:

```bash
python -m pytest -v
```

Expected result against the version of `models.py` reviewed on 1 December 2026:
**20 passed**. Tests use small synthetic arrays and require no API keys or data files.

`test_models.py` tests unit-level model behaviour. `test_sklearn_comparison.py` uses scikit-learn exclusively for validation, not for model implementations.

Note: This is a starter suite, not complete code coverage or proof of forecasting accuracy. Add tests for feature leakage, missing weeks, and any processing functions you personally own. Different model implementations might require changing the expectations when the contract intentionally changes.
