"""Metrics computation and reporting for carpet defect detection."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, roc_curve


@dataclass
class MetricsReport:
    """Container for evaluation metrics from a detection method."""

    method_name: str
    auroc: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    threshold: float = 0.5
    y_true: List[int] = field(default_factory=list)
    y_scores: List[float] = field(default_factory=list)

    def to_json(self, path: str):
        """Save metrics report to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "method_name": self.method_name,
            "auroc": self.auroc,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "threshold": self.threshold,
            "y_true": self.y_true,
            "y_scores": self.y_scores,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "MetricsReport":
        """Load metrics report from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


def compute_auroc(y_true: List[int], y_scores: List[float]) -> float:
    """Compute Area Under ROC Curve."""
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(roc_auc_score(y_true, y_scores))


def compute_precision_recall_f1(
    y_true: List[int], y_scores: List[float], threshold: float = 0.5
) -> dict:
    """Compute precision, recall, and F1 at a given threshold."""
    y_true = np.array(y_true)
    y_pred = (np.array(y_scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def compute_optimal_threshold(y_true: List[int], y_scores: List[float]) -> float:
    """Find threshold that maximizes F1 score."""
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    # Use Youden's J statistic
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx])


def build_metrics_report(
    method_name: str, y_true: List[int], y_scores: List[float], threshold: Optional[float] = None
) -> MetricsReport:
    """Build a complete MetricsReport from predictions."""
    if threshold is None:
        threshold = compute_optimal_threshold(y_true, y_scores)

    auroc = compute_auroc(y_true, y_scores)
    prf = compute_precision_recall_f1(y_true, y_scores, threshold)

    return MetricsReport(
        method_name=method_name,
        auroc=auroc,
        precision=prf["precision"],
        recall=prf["recall"],
        f1=prf["f1"],
        threshold=threshold,
        y_true=list(y_true) if not isinstance(y_true, list) else y_true,
        y_scores=[float(s) for s in y_scores],
    )
