"""Additional deterministic tests for DengueWatch model edge cases."""

import numpy as np
import pytest
from modelling.models import (
    LogisticRegressionWeighted,
    DecisionTreeScratch,
    RandomForestScratch,
    RegressionTreeScratch,
    GradientBoostingScratch,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


@pytest.fixture
def binary_data():
    return np.arange(6, dtype=float).reshape(-1, 1), np.array([0, 0, 0, 1, 1, 1])


def test_weighted_unweighted_option(binary_data):
    # Arrange
    X, y = binary_data
    model = LogisticRegressionWeighted(
        class_weight=None, n_iterations=500, learning_rate=0.1, l2=0.01
    )
    # Act
    model.fit(X, y)
    # Assert
    assert model.loss_history[-1] < model.loss_history[0]
    assert model.predict_proba(X)[-1] > model.predict_proba(X)[0]


def test_weighted_unfitted():
    with pytest.raises(ValueError, match="not been fitted"):
        LogisticRegressionWeighted().predict_proba([[1.0]])


@pytest.mark.parametrize("labels,expected", [([], 0), ([0, 0], 0), ([0, 1], 0.5)])
def test_gini_edges(labels, expected):
    assert DecisionTreeScratch._gini(labels) == pytest.approx(expected)


@pytest.mark.parametrize(
    "setting,count", [("sqrt", 2), ("log2", 2), (2, 2), (0.5, 2), (None, 4)]
)
def test_feature_selection(setting, count):
    # Arrange
    X = np.arange(24).reshape(6, 4)
    y = [0, 0, 0, 1, 1, 1]
    model = DecisionTreeScratch(max_features=setting, random_state=42).fit(X, y)
    # Act
    selected = model._get_feature_indices()
    # Assert
    assert len(set(selected)) == count
    assert np.all((selected >= 0) & (selected < 4))


@pytest.mark.parametrize("setting", ["bad", 0.0, 1.5, []])
def test_invalid_feature_selection(setting, binary_data):
    X, y = binary_data
    with pytest.raises(ValueError, match="max_features"):
        DecisionTreeScratch(max_features=setting).fit(X, y)


@pytest.mark.parametrize(
    "kwargs,X,y,expected",
    [
        ({"max_depth": 0}, [[0], [1]], [0, 1], 0.5),
        ({"min_samples_split": 3}, [[0], [1]], [0, 1], 0.5),
        ({"min_samples_leaf": 2}, [[0], [1]], [0, 1], 0.5),
        ({}, [[1], [1]], [0, 1], 0.5),
        ({}, [[0], [1]], [1, 1], 1.0),
    ],
)
def test_tree_leaf_conditions(kwargs, X, y, expected):
    model = DecisionTreeScratch(**kwargs).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), expected)
    np.testing.assert_array_equal(model.feature_importances_, [0.0])


@pytest.mark.parametrize(
    "X,y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [0]),
        (np.empty((0, 1)), []),
        ([[1], [2]], [0, 2]),
        ([[np.nan], [2]], [0, 1]),
    ],
)
def test_tree_invalid_training(X, y):
    with pytest.raises(ValueError):
        DecisionTreeScratch().fit(X, y)


def test_tree_single_prediction(binary_data):
    X, y = binary_data
    model = DecisionTreeScratch().fit(X, y)
    np.testing.assert_array_equal(model.predict_proba([0.0]), [0.0])


@pytest.mark.parametrize("X", [[[1.0, 2.0]], [[np.nan]]])
def test_tree_invalid_prediction(X, binary_data):
    model = DecisionTreeScratch().fit(*binary_data)
    with pytest.raises(ValueError):
        model.predict_proba(X)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_estimators=0),
        dict(max_depth=0),
        dict(min_samples_split=1),
        dict(min_samples_leaf=0),
        dict(bootstrap=1),
    ],
)
def test_forest_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RandomForestScratch(**kwargs)


@pytest.mark.parametrize(
    "X,y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [0]),
        (np.empty((0, 1)), []),
        (np.empty((2, 0)), [0, 1]),
        ([[1], [2]], [0, np.nan]),
        ([[1], [2]], [0, 2]),
    ],
)
def test_forest_invalid_training(X, y):
    with pytest.raises(ValueError):
        RandomForestScratch(n_estimators=2).fit(X, y)


@pytest.mark.parametrize("X", [[1.0], [[1.0, 2.0]], [[np.inf]]])
def test_forest_invalid_prediction(X, binary_data):
    model = RandomForestScratch(n_estimators=2, random_state=42).fit(*binary_data)
    with pytest.raises(ValueError):
        model.predict_proba(X)


def test_forest_without_bootstrap(binary_data):
    X, y = binary_data
    model = RandomForestScratch(
        n_estimators=3, bootstrap=False, max_features=None, random_state=42
    ).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    with pytest.raises(ValueError, match="threshold"):
        model.predict(X, threshold=1.1)


@pytest.mark.parametrize(
    "kwargs", [dict(max_depth=0), dict(min_samples_split=1), dict(min_samples_leaf=0)]
)
def test_regression_tree_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RegressionTreeScratch(**kwargs)


def test_regression_empty_error():
    assert RegressionTreeScratch._squared_error(np.array([])) == 0.0


@pytest.mark.parametrize(
    "kwargs,X,y,expected",
    [
        ({"min_samples_leaf": 2}, [[0], [1]], [2.0, 4.0], 3.0),
        ({}, [[0], [1]], [2.0, 2.0], 2.0),
        ({}, [[0], [0]], [2.0, 4.0], 3.0),
        ({"min_samples_leaf": 2}, [[0], [0], [0], [1]], [0.0, 1.0, 2.0, 3.0], 1.5),
    ],
)
def test_regression_tree_leaf_conditions(kwargs, X, y, expected):
    model = RegressionTreeScratch(**kwargs).fit(X, y)
    np.testing.assert_allclose(model.predict(X), expected)


@pytest.mark.parametrize(
    "X,y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [[0], [1]]),
        (np.empty((0, 1)), []),
        ([[1], [2]], [0]),
        ([[np.inf], [2]], [0, 1]),
    ],
)
def test_regression_tree_invalid_training(X, y):
    with pytest.raises(ValueError):
        RegressionTreeScratch().fit(X, y)


def test_regression_tree_unfitted():
    with pytest.raises(ValueError, match="not been fitted"):
        RegressionTreeScratch().predict([[1.0]])


@pytest.mark.parametrize("X", [[1.0], [[1.0, 2.0]], [[np.nan]]])
def test_regression_tree_invalid_prediction(X, binary_data):
    model = RegressionTreeScratch().fit(*binary_data)
    with pytest.raises(ValueError):
        model.predict(X)


@pytest.mark.parametrize(
    "X,y",
    [
        ([1, 2], [0, 1]),
        ([[1], [2]], [0]),
        ([[np.nan], [2]], [0, 1]),
        ([[1], [2]], [0, 2]),
    ],
)
def test_boosting_invalid_training(X, y):
    with pytest.raises(ValueError):
        GradientBoostingScratch().fit(X, y)


@pytest.mark.parametrize(
    "kwargs", [dict(n_estimators=0), dict(learning_rate=0), dict(tol=-1)]
)
def test_boosting_invalid_parameters(kwargs, binary_data):
    with pytest.raises(ValueError):
        GradientBoostingScratch(**kwargs).fit(*binary_data)


def test_boosting_stops_when_no_improvement(binary_data):
    X, y = binary_data
    model = GradientBoostingScratch(
        n_estimators=10, tol=1.0, min_samples_split=2, min_samples_leaf=1
    ).fit(X, y)
    assert len(model.trees_) == 0
    np.testing.assert_allclose(model.predict_proba(X), 0.5)
    np.testing.assert_array_equal(model.predict(X), np.ones(len(X)))


@pytest.mark.parametrize("X", [[[1.0, 2.0]], [[np.nan]]])
def test_boosting_invalid_prediction(X, binary_data):
    model = GradientBoostingScratch().fit(*binary_data)
    with pytest.raises(ValueError):
        model.predict_proba(X)


def test_regression_tree_reference(binary_data):
    X, y = binary_data
    y = y * 3.5 + 2
    actual = RegressionTreeScratch(max_depth=1).fit(X, y).predict(X)
    expected = DecisionTreeRegressor(max_depth=1, random_state=42).fit(X, y).predict(X)
    np.testing.assert_allclose(actual, expected)


def test_forest_reference(binary_data):
    X, y = binary_data
    actual = (
        RandomForestScratch(
            n_estimators=3, bootstrap=False, max_features=None, random_state=42
        )
        .fit(X, y)
        .predict_proba(X)
    )
    expected = (
        RandomForestClassifier(
            n_estimators=3, bootstrap=False, max_features=None, random_state=42
        )
        .fit(X, y)
        .predict_proba(X)[:, 1]
    )
    np.testing.assert_allclose(actual, expected)


def test_boosting_reference_classification(binary_data):
    # Different leaf update rules: compare classifications, not exact probabilities.
    X, y = binary_data
    params = dict(
        n_estimators=20,
        learning_rate=0.1,
        max_depth=1,
        min_samples_split=2,
        min_samples_leaf=1,
    )
    actual = GradientBoostingScratch(**params).fit(X, y).predict(X)
    expected = (
        GradientBoostingClassifier(**params, random_state=42).fit(X, y).predict(X)
    )
    np.testing.assert_array_equal(actual, expected)
