
import numpy as np


class LogisticRegressionScratch:

    def __init__(self, learning_rate=0.01, n_iterations=2000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.n_iterations):

            # Linear prediction
            z = np.dot(X, self.weights) + self.bias

            # Convert to probabilities
            y_pred = self.sigmoid(z)

            # Calculate gradients
            dw = np.dot(X.T, (y_pred - y)) / n_samples
            db = np.mean(y_pred - y)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Record binary cross-entropy loss
            eps = 1e-12
            loss = -np.mean(
                y * np.log(y_pred + eps)
                + (1 - y) * np.log(1 - y_pred + eps)
            )

            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)



class LogisticRegressionWeighted:

    def __init__(self, learning_rate=0.01,
                 n_iterations=3000, l2=0.01,
                 class_weight="balanced"):

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l2 = l2
        self.class_weight = class_weight
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        # Class weights
        if self.class_weight == "balanced":
            n_pos = np.sum(y == 1)
            n_neg = np.sum(y == 0)

            if n_pos == 0 or n_neg == 0:
                raise ValueError(
                    "Both classes must be present."
                )

            w_pos = n_samples / (2 * n_pos)
            w_neg = n_samples / (2 * n_neg)

            sample_weights = np.where(
                y == 1, w_pos, w_neg
            )
        elif self.class_weight is None:
            sample_weights = np.ones(n_samples)
        else:
            raise ValueError("Unsupported class_weight")

        eps = 1e-12

        for i in range(self.n_iterations):

            z = X @ self.weights + self.bias
            predictions = self.sigmoid(z)

            errors = (predictions - y) * sample_weights

            # Gradients, with L2 penalty on weights only
            dw = (X.T @ errors) / n_samples
            dw += self.l2 * self.weights

            db = np.sum(errors) / n_samples

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Weighted binary cross-entropy
            p = np.clip(predictions, eps, 1 - eps)

            loss = -np.mean(
                sample_weights *
                (y * np.log(p) +
                 (1 - y) * np.log(1 - p))
            )

            loss += 0.5 * self.l2 * np.sum(
                self.weights ** 2
            )

            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):

        if self.weights is None:
            raise ValueError("Model has not been fitted.")

        X = np.asarray(X, dtype=float)
        z = X @ self.weights + self.bias

        return self.sigmoid(z)

        # ============================================================
# Decision Tree Classifier from Scratch
# ============================================================

class DecisionTreeScratch:
    """
    Binary Decision Tree classifier implemented from scratch using NumPy.

    Parameters
    ----------
    max_depth : int or None
        Maximum depth of the tree.
        None means no explicit maximum depth.

    min_samples_split : int
        Minimum number of samples needed to attempt a split.

    min_samples_leaf : int
        Minimum number of samples that must remain in each child node.

    max_features : None, int, float, "sqrt", or "log2"
        Number of features randomly considered at each split.

        None:
            use all features

        int:
            use exactly this many features

        float between 0 and 1:
            use this proportion of features

        "sqrt":
            use sqrt(number of features)

        "log2":
            use log2(number of features)

    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=None
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

        self.root_ = None
        self.n_features_in_ = None
        self.feature_importances_ = None

        self._rng = None
        self._importance_raw = None


    # --------------------------------------------------------
    # Gini impurity
    # --------------------------------------------------------
    @staticmethod
    def _gini(y):
        """
        Calculate Gini impurity for binary labels.

        Gini = 1 - p0^2 - p1^2

        For binary classification this is equivalent to:
        2 * p * (1 - p)
        """
        y = np.asarray(y)

        if len(y) == 0:
            return 0.0

        p1 = np.mean(y == 1)
        p0 = 1.0 - p1

        return 1.0 - p0**2 - p1**2


    # --------------------------------------------------------
    # Decide how many features to consider at a node
    # --------------------------------------------------------
    def _get_feature_indices(self):
        n_features = self.n_features_in_

        if self.max_features is None:
            n_select = n_features

        elif isinstance(self.max_features, str):

            if self.max_features == "sqrt":
                n_select = max(1, int(np.sqrt(n_features)))

            elif self.max_features == "log2":
                n_select = max(1, int(np.log2(n_features)))

            else:
                raise ValueError(
                    "max_features must be None, int, float, "
                    "'sqrt', or 'log2'."
                )

        elif isinstance(self.max_features, (int, np.integer)):
            n_select = int(self.max_features)

        elif isinstance(self.max_features, (float, np.floating)):
            if not (0 < self.max_features <= 1):
                raise ValueError(
                    "If max_features is a float, it must be in (0, 1]."
                )

            n_select = max(
                1,
                int(np.ceil(self.max_features * n_features))
            )

        else:
            raise ValueError(
                "max_features must be None, int, float, "
                "'sqrt', or 'log2'."
            )

        n_select = min(n_select, n_features)

        if n_select == n_features:
            return np.arange(n_features)

        return self._rng.choice(
            n_features,
            size=n_select,
            replace=False
        )


    # --------------------------------------------------------
    # Find the best split
    # --------------------------------------------------------
    def _best_split(self, X, y):
        """
        Search all valid split thresholds for the selected features.

        Candidate thresholds are the midpoints between consecutive
        distinct feature values.
        """

        n_samples = len(y)

        if n_samples < self.min_samples_split:
            return None

        parent_gini = self._gini(y)

        if parent_gini == 0.0:
            return None

        best_gain = 0.0
        best_feature = None
        best_threshold = None

        feature_indices = self._get_feature_indices()

        for feature in feature_indices:

            x = X[:, feature]

            # Sort samples by this feature
            order = np.argsort(x, kind="mergesort")

            x_sorted = x[order]
            y_sorted = y[order]

            # Positions where consecutive feature values differ
            split_positions = np.where(
                x_sorted[:-1] != x_sorted[1:]
            )[0]

            if len(split_positions) == 0:
                continue

            # Cumulative number of positive labels
            cumulative_positive = np.cumsum(y_sorted)

            total_positive = cumulative_positive[-1]

            for pos in split_positions:

                n_left = pos + 1
                n_right = n_samples - n_left

                # Enforce minimum leaf size
                if (
                    n_left < self.min_samples_leaf
                    or n_right < self.min_samples_leaf
                ):
                    continue

                positive_left = cumulative_positive[pos]
                positive_right = (
                    total_positive - positive_left
                )

                p_left = positive_left / n_left
                p_right = positive_right / n_right

                gini_left = 2.0 * p_left * (1.0 - p_left)
                gini_right = 2.0 * p_right * (1.0 - p_right)

                weighted_child_gini = (
                    (n_left / n_samples) * gini_left
                    + (n_right / n_samples) * gini_right
                )

                gain = parent_gini - weighted_child_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature

                    best_threshold = (
                        x_sorted[pos]
                        + x_sorted[pos + 1]
                    ) / 2.0

        if best_feature is None:
            return None

        return best_feature, best_threshold, best_gain


    # --------------------------------------------------------
    # Recursively build the tree
    # --------------------------------------------------------
    def _build_tree(self, X, y, depth):
        n_samples = len(y)

        positive_probability = float(np.mean(y))

        node = {
            "is_leaf": True,
            "probability": positive_probability,
            "n_samples": n_samples,
            "depth": depth
        }

        # Stop if the node contains only one class
        if np.all(y == y[0]):
            return node

        # Stop if maximum depth reached
        if (
            self.max_depth is not None
            and depth >= self.max_depth
        ):
            return node

        # Stop if there are too few samples
        if n_samples < self.min_samples_split:
            return node

        split = self._best_split(X, y)

        if split is None:
            return node

        feature, threshold, gain = split

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)

        # Extra safety check
        if (
            n_left < self.min_samples_leaf
            or n_right < self.min_samples_leaf
        ):
            return node

        # Feature importance contribution:
        # number of observations at node × impurity reduction
        self._importance_raw[feature] += (
            n_samples * gain
        )

        node = {
            "is_leaf": False,
            "feature": feature,
            "threshold": threshold,
            "gain": gain,
            "probability": positive_probability,
            "n_samples": n_samples,
            "depth": depth
        }

        node["left"] = self._build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        node["right"] = self._build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        return node


    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------
    def fit(self, X, y):
        """
        Train the Decision Tree.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of rows."
            )

        if len(X) == 0:
            raise ValueError("Training data is empty.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError(
                "DecisionTreeScratch currently supports "
                "binary labels 0 and 1 only."
            )

        if np.isnan(X).any():
            raise ValueError(
                "X contains NaN values. "
                "Handle missing features before fitting."
            )

        self.n_features_in_ = X.shape[1]

        self._rng = np.random.default_rng(
            self.random_state
        )

        self._importance_raw = np.zeros(
            self.n_features_in_,
            dtype=float
        )

        self.root_ = self._build_tree(
            X,
            y,
            depth=0
        )

        total_importance = self._importance_raw.sum()

        if total_importance > 0:
            self.feature_importances_ = (
                self._importance_raw / total_importance
            )
        else:
            self.feature_importances_ = np.zeros(
                self.n_features_in_,
                dtype=float
            )

        return self


    # --------------------------------------------------------
    # Predict probability for one observation
    # --------------------------------------------------------
    def _predict_one_probability(self, x):
        node = self.root_

        while not node["is_leaf"]:

            feature = node["feature"]
            threshold = node["threshold"]

            if x[feature] <= threshold:
                node = node["left"]
            else:
                node = node["right"]

        return node["probability"]


    # --------------------------------------------------------
    # Predict probabilities
    # --------------------------------------------------------
    def predict_proba(self, X):
        """
        Return P(y=1) for each observation.

        Unlike scikit-learn, this method deliberately returns
        a one-dimensional probability array because that matches
        the interface used by the DengueWatch project.
        """

        if self.root_ is None:
            raise ValueError(
                "The model has not been fitted yet."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, "
                f"but received {X.shape[1]}."
            )

        if np.isnan(X).any():
            raise ValueError(
                "X contains NaN values."
            )

        probabilities = np.array([
            self._predict_one_probability(x)
            for x in X
        ])

        return probabilities


    # --------------------------------------------------------
    # Binary prediction
    # --------------------------------------------------------
    def predict(self, X, threshold=0.5):
        """
        Convert probabilities into 0/1 predictions.
        """

        probabilities = self.predict_proba(X)

        return (
            probabilities >= threshold
        ).astype(int)

class RandomForestScratch:
    """
    Random Forest classifier implemented from scratch using NumPy
    and the existing DecisionTreeScratch class.

    Parameters
    ----------
    n_estimators : int
        Number of decision trees in the forest.

    max_depth : int or None
        Maximum depth of each decision tree.

    min_samples_split : int
        Minimum number of samples required to split a node.

    min_samples_leaf : int
        Minimum number of samples required in a leaf.

    max_features : int, float, str or None
        Number of features considered at each split.
        Passed directly to DecisionTreeScratch.

        Examples:
        None   -> use all features
        "sqrt" -> approximately sqrt(number of features)
        "log2" -> approximately log2(number of features)

        This assumes DecisionTreeScratch already supports these values.

    bootstrap : bool
        If True, each tree is trained using a bootstrap sample
        drawn with replacement.

    random_state : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        random_state=None
    ):
        # -----------------------------
        # Validate hyperparameters
        # -----------------------------
        if not isinstance(n_estimators, int) or n_estimators <= 0:
            raise ValueError("n_estimators must be a positive integer.")
        if max_depth is not None:
            if not isinstance(max_depth, int) or max_depth <= 0:
                raise ValueError(
                    "max_depth must be None or a positive integer."
                )

        if not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise ValueError(
                "min_samples_split must be an integer >= 2."
            )

        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError(
                "min_samples_leaf must be an integer >= 1."
            )

        if not isinstance(bootstrap, bool):
            raise ValueError("bootstrap must be True or False.")

        # -----------------------------
        # Store parameters
        # -----------------------------
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        # -----------------------------
        # Attributes created during fit
        # -----------------------------
        self.trees_ = []
        self.feature_importances_ = None
        self.n_features_in_ = None
        self.is_fitted_ = False

    def fit(self, X, y):
        """
        Fit the Random Forest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.

        y : array-like of shape (n_samples,)
            Binary class labels containing only 0 and 1.

        Returns
        -------
        self
        """

        # -----------------------------
        # Convert inputs to NumPy arrays
        # -----------------------------
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)

        # -----------------------------
        # Basic validation
        # -----------------------------
        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array.")

        if y.ndim != 1:
            raise ValueError("y must be a 1-dimensional array.")

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must contain the same number of observations."
            )

        if X.shape[0] == 0:
            raise ValueError("X and y cannot be empty.")

        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X contains NaN or infinite values."
            )

        if not np.all(np.isfinite(y.astype(float))):
            raise ValueError(
                "y contains NaN or infinite values."
            )

        unique_labels = np.unique(y)

        if not np.all(np.isin(unique_labels, [0, 1])):
            raise ValueError(
                "RandomForestScratch supports binary labels 0 and 1 only."
            )

        # -----------------------------
        # Save input dimensionality
        # -----------------------------
        n_samples, n_features = X.shape

        self.n_features_in_ = n_features
        self.trees_ = []

        # Random number generator used by the whole forest.
        rng = np.random.default_rng(self.random_state)

        # -----------------------------
        # Train each tree
        # -----------------------------
        for tree_number in range(self.n_estimators):

            # Give every tree a different but reproducible seed.
            tree_seed = int(
                rng.integers(0, np.iinfo(np.int32).max)
            )

            # -----------------------------------------
            # Bootstrap sampling
            # -----------------------------------------
            if self.bootstrap:
                sample_indices = rng.integers(
                    0,
                    n_samples,
                    size=n_samples
                )
            else:
                sample_indices = np.arange(n_samples)

            X_sample = X[sample_indices]
            y_sample = y[sample_indices]

            # -----------------------------------------
            # Create a Decision Tree
            # -----------------------------------------
            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=tree_seed
            )

            # -----------------------------------------
            # Train the tree
            # -----------------------------------------
            tree.fit(X_sample, y_sample)

            self.trees_.append(tree)

        # ---------------------------------------------
        # Aggregate feature importance across trees
        # ---------------------------------------------
        importances = np.zeros(n_features, dtype=float)

        for tree in self.trees_:
            tree_importance = np.asarray(
                tree.feature_importances_,
                dtype=float
            )

            if tree_importance.shape[0] != n_features:
                raise ValueError(
                    "A DecisionTreeScratch returned an invalid "
                    "feature_importances_ length."
                )

            importances += tree_importance

        importances /= self.n_estimators

        # Normalise so importances sum to 1 when possible.
        importance_sum = importances.sum()

        if importance_sum > 0:
            importances /= importance_sum

        self.feature_importances_ = importances
        self.is_fitted_ = True

        return self

    def predict_proba(self, X):
        """
        Predict probability of class 1.

        The probability is the average prediction from
        all decision trees.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        probabilities : ndarray of shape (n_samples,)
            Probability of class 1.
        """

        if not self.is_fitted_:
            raise ValueError(
                "RandomForestScratch has not been fitted yet."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but the model "
                f"was trained with {self.n_features_in_} features."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X contains NaN or infinite values."
            )

        # Matrix:
        # rows    = observations
        # columns = trees
        tree_probabilities = np.column_stack([
            tree.predict_proba(X)
            for tree in self.trees_
        ])

        # Random Forest probability =
        # average probability across trees
        probabilities = np.mean(
            tree_probabilities,
            axis=1
        )

        return probabilities

    def predict(self, X, threshold=0.5):
        """
        Convert predicted probabilities into binary predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        threshold : float
            Probability threshold used to predict class 1.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """

        if not 0 <= threshold <= 1:
            raise ValueError(
                "threshold must be between 0 and 1."
            )

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)

# ============================================================
# Regression Tree from Scratch (base learner for Gradient Boosting)
# ============================================================

class RegressionTreeScratch:
    """NumPy regression tree with squared-error splits and mean-valued leaves.

    This is a continuous-target tree intended for a future binary
    GradientBoostingScratch classifier. It is NOT a classifier itself.
    """

    def __init__(self, max_depth=3, min_samples_split=2,
                 min_samples_leaf=1):
        if max_depth is not None and (not isinstance(max_depth, (int, np.integer))
                                      or isinstance(max_depth, (bool, np.bool_))
                                      or max_depth < 1):
            raise ValueError("max_depth must be None or a positive integer.")
        if (not isinstance(min_samples_split, (int, np.integer))
                or isinstance(min_samples_split, (bool, np.bool_))
                or min_samples_split < 2):
            raise ValueError("min_samples_split must be an integer >= 2.")
        if (not isinstance(min_samples_leaf, (int, np.integer))
                or isinstance(min_samples_leaf, (bool, np.bool_))
                or min_samples_leaf < 1):
            raise ValueError("min_samples_leaf must be an integer >= 1.")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root_ = None
        self.n_features_in_ = None

    @staticmethod
    def _squared_error(y):
        """Sum of squared differences from the mean."""
        if len(y) == 0:
            return 0.0
        return float(np.sum((y - np.mean(y)) ** 2))

    def _best_split(self, X, y):
        """Find lowest squared-error split using sorted cumulative sums.

        Sorting once per feature avoids recomputing every candidate subset's
        mean and error. Ties keep the first encountered best split.
        """
        n_samples, n_features = X.shape
        best_feature, best_threshold = None, None
        best_error = self._squared_error(y)
        min_leaf = self.min_samples_leaf

        for feature in range(n_features):
            order = np.argsort(X[:, feature], kind="mergesort")
            xs, ys = X[order, feature], y[order]
            positions = np.flatnonzero(xs[:-1] != xs[1:])
            positions = positions[(positions + 1 >= min_leaf) &
                                  (n_samples - positions - 1 >= min_leaf)]
            if len(positions) == 0:
                continue

            sums = np.cumsum(ys)
            sums_sq = np.cumsum(ys ** 2)
            n_left = positions + 1
            n_right = n_samples - n_left
            left_sum = sums[positions]
            right_sum = sums[-1] - left_sum
            left_sq = sums_sq[positions]
            right_sq = sums_sq[-1] - left_sq
            errors = ((left_sq - left_sum ** 2 / n_left) +
                      (right_sq - right_sum ** 2 / n_right))
            candidate = int(np.argmin(errors))
            error = float(max(errors[candidate], 0.0))
            if error < best_error - 1e-12:
                pos = int(positions[candidate])
                best_error = error
                best_feature = feature
                # Avoid overflow from adding two large floating-point values.
                best_threshold = float(xs[pos] + (xs[pos + 1] - xs[pos]) / 2)
        return best_feature, best_threshold

    def _build_tree(self, X, y, depth):
        leaf = {"value": float(np.mean(y))}
        if self.max_depth is not None and depth >= self.max_depth:
            return leaf
        if len(y) < self.min_samples_split or len(y) < 2 * self.min_samples_leaf:
            return leaf
        if np.all(y == y[0]):
            return leaf

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return leaf
        left = X[:, feature] <= threshold
        return {"feature": feature, "threshold": threshold,
                "left": self._build_tree(X[left], y[left], depth + 1),
                "right": self._build_tree(X[~left], y[~left], depth + 1)}

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if len(X) == 0 or X.shape[1] == 0:
            raise ValueError("X needs at least one row and one feature.")
        if len(X) != len(y):
            raise ValueError("X and y must have equal lengths.")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")

        self.n_features_in_ = X.shape[1]
        self.root_ = self._build_tree(X, y, depth=0)
        return self

    def _predict_one(self, x):
        node = self.root_
        while "value" not in node:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    def predict(self, X):
        if self.root_ is None:
            raise ValueError("Model has not been fitted.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Incorrect number of features.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")
        return np.array([self._predict_one(x) for x in X], dtype=float)



class GradientBoostingScratch:
    """Binary logistic-loss gradient boosting using NumPy regression trees."""

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=2,
        min_samples_split=20,
        min_samples_leaf=10,
        tol=1e-8,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tol = tol

    @staticmethod
    def _sigmoid(z):
        z = np.asarray(z, dtype=float)
        result = np.empty_like(z)
        positive = z >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        result[~positive] = exp_z / (1.0 + exp_z)
        return result

    @staticmethod
    def _log_loss(y, raw_scores):
        # Stable binary cross-entropy from raw log-odds
        return float(np.mean(
            np.logaddexp(0.0, raw_scores) - y * raw_scores
        ))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if len(y) != len(X):
            raise ValueError("X and y have inconsistent lengths.")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must be finite.")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("Binary labels must be 0 or 1.")
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1].")
        if self.tol < 0:
            raise ValueError("tol cannot be negative.")

        self.n_features_in_ = X.shape[1]
        self.trees_ = []
        self.train_loss_ = []

        # Initial model: constant prediction from hotspot prevalence
        prevalence = float(np.clip(np.mean(y), 1e-6, 1 - 1e-6))
        self.init_log_odds_ = float(np.log(prevalence / (1 - prevalence)))

        raw_scores = np.full(len(y), self.init_log_odds_, dtype=float)
        previous_loss = self._log_loss(y, raw_scores)
        self.train_loss_.append(previous_loss)

        for _ in range(self.n_estimators):
            probabilities = self._sigmoid(raw_scores)

            # Negative gradient of binary logistic loss
            residuals = y - probabilities

            tree = RegressionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X, residuals)

            correction = np.asarray(tree.predict(X), dtype=float).reshape(-1)

            if correction.shape != (len(y),) or not np.all(np.isfinite(correction)):
                raise ValueError("Regression tree produced invalid corrections.")

            candidate_scores = raw_scores + self.learning_rate * correction

            if not np.all(np.isfinite(candidate_scores)):
                raise ValueError("Non-finite boosting scores.")

            candidate_loss = self._log_loss(y, candidate_scores)

            # Stop if this tree does not improve training loss enough
            if not np.isfinite(candidate_loss):
                raise ValueError("Non-finite logistic loss.")

            if previous_loss - candidate_loss <= self.tol:
                break

            self.trees_.append(tree)
            self.train_loss_.append(candidate_loss)
            raw_scores = candidate_scores
            previous_loss = candidate_loss

        return self

    def predict_proba(self, X):
        if not hasattr(self, "trees_"):
            raise RuntimeError("Fit the model before predicting.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Incorrect prediction feature shape.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Prediction features must be finite.")

        raw_scores = np.full(X.shape[0], self.init_log_odds_, dtype=float)

        for tree in self.trees_:
            correction = np.asarray(tree.predict(X), dtype=float).reshape(-1)
            if correction.shape != (len(X),):
                raise ValueError("Invalid regression-tree prediction shape.")
            raw_scores += self.learning_rate * correction

        if not np.all(np.isfinite(raw_scores)):
            raise ValueError("Non-finite prediction scores.")

        return self._sigmoid(raw_scores)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
