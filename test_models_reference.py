
"""Independent verification of DengueWatch custom ML models.

scikit-learn is used ONLY in this verification file.
Production models remain implemented in models.py.
Synthetic data only. No 2020 holdout data.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from models import LogisticRegressionScratch


def test_logistic_regression():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(200, 3))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 2]
    y = (logits > 0).astype(int)

    custom = LogisticRegressionScratch(
        learning_rate=0.1,
        n_iterations=5000
    )
    custom.fit(X, y)

    reference = LogisticRegression(
        C=1e6,
        max_iter=5000
    )
    reference.fit(X, y)

    custom_probs = np.asarray(custom.predict_proba(X))
    reference_probs = reference.predict_proba(X)[:, 1]

    assert custom_probs.shape == (200,)
    assert np.all(np.isfinite(custom_probs))
    assert np.all((custom_probs >= 0) & (custom_probs <= 1))

    custom_predictions = (custom_probs >= 0.5).astype(int)
    reference_predictions = (reference_probs >= 0.5).astype(int)

    custom_accuracy = accuracy_score(y, custom_predictions)
    reference_accuracy = accuracy_score(y, reference_predictions)

    print("Custom LR accuracy:", round(custom_accuracy, 4))
    print("Reference LR accuracy:", round(reference_accuracy, 4))

    assert custom_accuracy >= 0.95
    assert abs(custom_accuracy - reference_accuracy) <= 0.05

    print("Logistic Regression verification PASSED")



# Step 21D.6 - Decision Tree verification

def test_decision_tree():
    from sklearn.tree import DecisionTreeClassifier
    from models import DecisionTreeScratch

    # Simple synthetic dataset with clear split boundaries
    X = np.array([
        [0.1, 0.2],
        [0.2, 0.1],
        [0.3, 0.4],
        [0.4, 0.3],
        [0.6, 0.7],
        [0.7, 0.6],
        [0.8, 0.9],
        [0.9, 0.8]
    ])

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    custom = DecisionTreeScratch(
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42
    )

    reference = DecisionTreeClassifier(
        criterion="gini",
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42
    )

    custom.fit(X, y)
    reference.fit(X, y)

    custom_probs = np.asarray(custom.predict_proba(X))
    reference_probs = reference.predict_proba(X)[:, 1]

    assert custom_probs.shape == (8,)
    assert np.all(np.isfinite(custom_probs))
    assert np.all((custom_probs >= 0) & (custom_probs <= 1))

    custom_preds = (custom_probs >= 0.5).astype(int)
    reference_preds = (reference_probs >= 0.5).astype(int)

    custom_accuracy = np.mean(custom_preds == y)
    reference_accuracy = np.mean(reference_preds == y)

    print("Custom DT accuracy:", round(custom_accuracy, 4))
    print("Reference DT accuracy:", round(reference_accuracy, 4))

    assert custom_accuracy == 1.0
    assert reference_accuracy == 1.0
    assert np.array_equal(custom_preds, reference_preds)

    print("Decision Tree verification PASSED")



# Step 21D.9 - Random Forest verification

def test_random_forest():
    from sklearn.ensemble import RandomForestClassifier
    from models import RandomForestScratch

    rng = np.random.default_rng(42)

    # Synthetic nonlinear classification problem
    X = rng.normal(size=(400, 4))

    y = (
        (X[:, 0] > 0) &
        (X[:, 1] > 0)
        |
        (X[:, 2] > 1)
    ).astype(int)

    # First 300 observations for training
    X_train, X_test = X[:300], X[300:]
    y_train, y_test = y[:300], y[300:]

    params = dict(
        n_estimators=30,
        max_depth=4,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=42
    )

    custom = RandomForestScratch(**params)

    reference = RandomForestClassifier(
        **params,
        criterion="gini",
        n_jobs=1
    )

    custom.fit(X_train, y_train)
    reference.fit(X_train, y_train)

    custom_probs = np.asarray(
        custom.predict_proba(X_test)
    )

    reference_probs = reference.predict_proba(X_test)[:, 1]

    assert custom_probs.shape == (100,)
    assert np.all(np.isfinite(custom_probs))
    assert np.all((custom_probs >= 0) & (custom_probs <= 1))

    custom_preds = (custom_probs >= 0.5).astype(int)
    reference_preds = (reference_probs >= 0.5).astype(int)

    custom_accuracy = np.mean(custom_preds == y_test)
    reference_accuracy = np.mean(reference_preds == y_test)

    print("Custom RF accuracy:", round(custom_accuracy, 4))
    print("Reference RF accuracy:", round(reference_accuracy, 4))

    assert custom_accuracy >= 0.75
    assert reference_accuracy >= 0.75

    print("Random Forest verification PASSED")



# Step 21D.13 - Gradient Boosting verification

def test_gradient_boosting():
    from sklearn.ensemble import GradientBoostingClassifier
    from models import GradientBoostingScratch

    rng = np.random.default_rng(42)

    # Synthetic nonlinear binary classification
    X = rng.normal(size=(400, 4))

    y = (
        ((X[:, 0] > 0) & (X[:, 1] > 0))
        | (X[:, 2] > 1)
    ).astype(int)

    X_train, X_test = X[:300], X[300:]
    y_train, y_test = y[:300], y[300:]

    params = dict(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=2,
        min_samples_split=10,
        min_samples_leaf=5
    )

    custom = GradientBoostingScratch(
        **params,
        tol=1e-8
    )

    reference = GradientBoostingClassifier(
        **params,
        loss="log_loss",
        random_state=42
    )

    custom.fit(X_train, y_train)
    reference.fit(X_train, y_train)

    custom_probs = np.asarray(custom.predict_proba(X_test))
    reference_probs = reference.predict_proba(X_test)[:, 1]

    assert custom_probs.shape == (100,)
    assert np.all(np.isfinite(custom_probs))
    assert np.all((custom_probs >= 0) & (custom_probs <= 1))

    custom_preds = (custom_probs >= 0.5).astype(int)
    reference_preds = (reference_probs >= 0.5).astype(int)

    custom_accuracy = np.mean(custom_preds == y_test)
    reference_accuracy = np.mean(reference_preds == y_test)

    print("Custom GB accuracy:", round(custom_accuracy, 4))
    print("Reference GB accuracy:", round(reference_accuracy, 4))

    # Basic learning checks
    assert custom_accuracy >= 0.70
    assert reference_accuracy >= 0.70

    # Verify training loss improves
    losses = np.asarray(custom.train_loss_, dtype=float)

    assert len(losses) >= 2
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]

    print("Initial custom GB loss:", round(losses[0], 4))
    print("Final custom GB loss:", round(losses[-1], 4))

    print("Gradient Boosting verification PASSED")



# Step 21D.20 - Regression Tree verification

def test_regression_tree():
    from sklearn.tree import DecisionTreeRegressor
    from models import RegressionTreeScratch

    X = np.arange(8, dtype=float).reshape(-1, 1)

    y = np.array([
        -0.8, -0.6, -0.7, -0.5,
         0.5,  0.7,  0.6,  0.8
    ])

    custom = RegressionTreeScratch(
        max_depth=1,
        min_samples_split=2,
        min_samples_leaf=2
    )

    reference = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=1,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=42
    )

    custom.fit(X, y)
    reference.fit(X, y)

    custom_predictions = custom.predict(X)
    reference_predictions = reference.predict(X)

    assert custom_predictions.shape == (8,)
    assert np.all(np.isfinite(custom_predictions))

    assert np.allclose(
        custom_predictions,
        reference_predictions,
        atol=1e-10
    )

    assert np.isclose(
        custom.root_["threshold"],
        reference.tree_.threshold[0],
        atol=1e-10
    )

    print("Regression Tree verification PASSED")



# Step 21D.24 - Weighted Logistic Regression verification

def test_weighted_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    from models import LogisticRegressionWeighted

    rng = np.random.default_rng(42)

    X = rng.normal(size=(500, 3))

    logits = (
        -2.5
        + 1.5 * X[:, 0]
        - 1.0 * X[:, 1]
        + 0.5 * X[:, 2]
    )

    true_probs = 1 / (1 + np.exp(-logits))
    y = rng.binomial(1, true_probs)

    X_train, X_test = X[:400], X[400:]
    y_train = y[:400]

    custom = LogisticRegressionWeighted(
        learning_rate=0.05,
        n_iterations=5000,
        l2=0.01,
        class_weight="balanced"
    )

    reference = LogisticRegression(
        class_weight="balanced",
        C=1 / (400 * 0.01),
        max_iter=5000,
        solver="lbfgs"
    )

    custom.fit(X_train, y_train)
    reference.fit(X_train, y_train)

    custom_probs = np.asarray(
        custom.predict_proba(X_test)
    )

    reference_probs = reference.predict_proba(X_test)[:, 1]

    assert custom_probs.shape == (100,)
    assert np.all(np.isfinite(custom_probs))
    assert np.all((custom_probs >= 0) & (custom_probs <= 1))

    agreement = np.mean(
        (custom_probs >= 0.5) == (reference_probs >= 0.5)
    )

    mae = np.mean(np.abs(custom_probs - reference_probs))

    print("Weighted LR agreement:", round(float(agreement), 4))
    print("Weighted LR probability MAE:", round(float(mae), 6))

    assert agreement >= 0.95
    assert mae < 0.05

    print("Weighted Logistic Regression verification PASSED")


if __name__ == "__main__":
    test_logistic_regression()
    test_decision_tree()
    test_random_forest()
    test_gradient_boosting()
    test_regression_tree()
    test_weighted_logistic_regression()
