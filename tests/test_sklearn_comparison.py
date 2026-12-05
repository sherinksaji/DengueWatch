"""Separate reference tests: scikit-learn is used here ONLY for checking models."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from modelling.models import DecisionTreeScratch, LogisticRegressionScratch


def test_decision_tree_matches_sklearn_on_clear_split():
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    ours = DecisionTreeScratch(max_depth=1, random_state=42).fit(X, y)
    reference = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), reference.predict_proba(X)[:, 1])


def test_logistic_predictions_agree_with_sklearn_on_simple_data():
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    ours = LogisticRegressionScratch(learning_rate=0.1, n_iterations=500).fit(X, y)
    reference = LogisticRegression(C=1e4).fit(X, y)
    # Compare classification direction, NOT exact probabilities: optimisation differs.
    np.testing.assert_array_equal(
        ours.predict_proba(X) >= 0.5, reference.predict_proba(X)[:, 1] >= 0.5
    )
