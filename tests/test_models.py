"""Fast, deterministic unit tests for DengueWatch scratch models."""

import numpy as np
import pytest

from modelling.models import (
    LogisticRegressionScratch,
    LogisticRegressionWeighted,
    DecisionTreeScratch,
    RandomForestScratch,
    RegressionTreeScratch,
    GradientBoostingScratch,
)


@pytest.fixture
def simple_binary_data():
    # Easy, clearly separated classes. No real dengue data needed.
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    return X, y


@pytest.mark.parametrize(
    "model",
    [
        LogisticRegressionScratch(learning_rate=0.1, n_iterations=500),
        LogisticRegressionWeighted(learning_rate=0.1, n_iterations=500, l2=0.01),
        DecisionTreeScratch(max_depth=2, random_state=42),
        RandomForestScratch(n_estimators=8, max_depth=2, random_state=42),
        GradientBoostingScratch(
            n_estimators=20, max_depth=1, min_samples_split=2, min_samples_leaf=1
        ),
    ],
)
def test_classifier_returns_valid_probabilities(model, simple_binary_data):
    X, y = simple_binary_data
    assert model.fit(X, y) is model
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (len(X),)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_logistic_learns_separable_data(simple_binary_data):
    X, y = simple_binary_data
    model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=500).fit(X, y)
    p = model.predict_proba(X)
    assert np.all(p[y == 0] < 0.5)
    assert np.all(p[y == 1] > 0.5)
    assert len(model.loss_history) == 500
    assert model.loss_history[-1] < model.loss_history[0]


def test_weighted_logistic_rejects_single_class(simple_binary_data):
    X, _ = simple_binary_data
    with pytest.raises(ValueError, match="Both classes"):
        LogisticRegressionWeighted().fit(X, np.zeros(len(X)))


def test_weighted_logistic_rejects_unsupported_class_weight(simple_binary_data):
    X, y = simple_binary_data
    with pytest.raises(ValueError, match="Unsupported class_weight"):
        LogisticRegressionWeighted(class_weight="invalid").fit(X, y)


def test_tree_gini_known_answer():
    # 2 positive and 2 negative samples: Gini = 1 - .5² - .5² = .5
    assert DecisionTreeScratch._gini([0, 0, 1, 1]) == pytest.approx(0.5)
    assert DecisionTreeScratch._gini([1, 1, 1]) == pytest.approx(0)


def test_tree_splits_simple_data(simple_binary_data):
    X, y = simple_binary_data
    model = DecisionTreeScratch(max_depth=1, random_state=42).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    assert model.feature_importances_.sum() == pytest.approx(1.0)


def test_random_forest_reproducible(simple_binary_data):
    X, y = simple_binary_data
    params = dict(n_estimators=12, max_depth=2, random_state=42)
    first = RandomForestScratch(**params).fit(X, y)
    second = RandomForestScratch(**params).fit(X, y)
    np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X))
    assert len(first.trees_) == 12


def test_forest_prediction_is_mean_of_trees(simple_binary_data):
    X, y = simple_binary_data
    model = RandomForestScratch(n_estimators=5, random_state=42).fit(X, y)
    expected = np.mean([tree.predict_proba(X) for tree in model.trees_], axis=0)
    np.testing.assert_allclose(model.predict_proba(X), expected)


def test_forest_rejects_missing_values(simple_binary_data):
    X, y = simple_binary_data
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        RandomForestScratch(n_estimators=3).fit(X, y)


def test_regression_tree_fits_simple_constant_targets():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([2.0, 2.0, 7.0, 7.0])
    model = RegressionTreeScratch(max_depth=1).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y)


def test_gradient_boosting_reduces_training_loss(simple_binary_data):
    X, y = simple_binary_data
    model = GradientBoostingScratch(
        n_estimators=30, max_depth=1, min_samples_split=2, min_samples_leaf=1
    ).fit(X, y)
    assert len(model.trees_) > 0
    assert model.train_loss_[-1] < model.train_loss_[0]


def test_tree_predict_before_fit_fails():
    with pytest.raises(ValueError, match="not been fitted"):
        DecisionTreeScratch().predict_proba([[0.0]])


def test_forest_predict_before_fit_fails():
    with pytest.raises(ValueError, match="not been fitted"):
        RandomForestScratch(n_estimators=3).predict_proba([[0.0]])


def test_boosting_predict_before_fit_fails():
    with pytest.raises(RuntimeError, match="Fit"):
        GradientBoostingScratch().predict_proba([[0.0]])
