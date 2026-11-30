"""
DengueWatch evaluation metrics (NumPy only).

average_precision      PR-AUC: the headline metric
precision_recall_f1    for yes/no predictions
paired_bootstrap       is model A really better than model B? (gain in PR-AUC with a 95% interval,
                       resampling whole weeks so both are scored on the same rows)
"""

from __future__ import annotations

import numpy as np


def average_precision(y, score) -> float:
    """Area under the precision-recall curve, as the sum over thresholds of
    (recall gained) x (precision at that threshold). Tied scores form one threshold."""
    y, s = np.asarray(y, float), np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    positives = y.sum()
    if positives == 0:
        return float("nan")
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # last row of each tie group
    tp, fp = tp[ends], fp[ends]
    precision, recall = tp / (tp + fp), tp / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_recall_f1(y, pred) -> tuple[float, float, float]:
    """For yes/no predictions. Returns 0 instead of dividing by zero."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = np.sum(y & pred)
    precision = tp / pred.sum() if pred.sum() else 0.0
    recall = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def paired_bootstrap(y, score_a, score_b, groups, n=500, seed=42):
    """PR-AUC(a) - PR-AUC(b) with a 95% interval, resampling whole groups (e.g. weeks) so
    both models are scored on exactly the same resampled rows."""
    y, a, b, groups = map(np.asarray, (y, score_a, score_b, groups))
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        if 0 < y[idx].sum() < len(idx):
            diffs.append(average_precision(y[idx], a[idx]) - average_precision(y[idx], b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": average_precision(y, a) - average_precision(y, b), "ci_low": lo, "ci_high": hi,
            "significant": bool(lo > 0)}
