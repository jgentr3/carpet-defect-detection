"""Threshold optimization for Gabor-based defect detection."""

from typing import List, Tuple

import numpy as np
from sklearn.metrics import f1_score


def optimize_threshold(
    good_scores: List[float],
    defect_scores: List[float],
    num_steps: int = 50,
) -> Tuple[float, float]:
    """Find the optimal threshold via grid search to maximize F1 score.

    Args:
        good_scores: Anomaly scores for good (normal) images.
        defect_scores: Anomaly scores for defective images.
        num_steps: Number of threshold candidates to evaluate.

    Returns:
        Tuple of (best_threshold, best_f1_score).
    """
    all_scores = np.array(good_scores + defect_scores)
    y_true = np.array([0] * len(good_scores) + [1] * len(defect_scores))

    min_score = all_scores.min()
    max_score = all_scores.max()
    thresholds = np.linspace(min_score, max_score, num_steps)

    best_threshold = 0.5
    best_f1 = 0.0

    for thresh in thresholds:
        y_pred = (all_scores >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(thresh)

    return best_threshold, best_f1
