"""Tests for metrics computation and reporting."""

import os
import tempfile

import pytest

from src.utils.metrics import (
    compute_auroc,
    compute_precision_recall_f1,
    compute_optimal_threshold,
    build_metrics_report,
    MetricsReport,
)


class TestAUROC:
    def test_perfect_separation(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        assert compute_auroc(y_true, y_scores) == 1.0

    def test_random_scores(self):
        y_true = [0, 1, 0, 1]
        y_scores = [0.5, 0.5, 0.5, 0.5]
        auroc = compute_auroc(y_true, y_scores)
        assert 0.0 <= auroc <= 1.0

    def test_single_class_returns_zero(self):
        y_true = [0, 0, 0]
        y_scores = [0.1, 0.2, 0.3]
        assert compute_auroc(y_true, y_scores) == 0.0


class TestPrecisionRecallF1:
    def test_perfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_scores = [0.1, 0.2, 0.8, 0.9]
        result = compute_precision_recall_f1(y_true, y_scores, threshold=0.5)
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0
        assert result["f1"] == 1.0

    def test_all_wrong(self):
        y_true = [1, 1, 0, 0]
        y_scores = [0.1, 0.2, 0.8, 0.9]
        result = compute_precision_recall_f1(y_true, y_scores, threshold=0.5)
        assert result["precision"] == 0.0


class TestOptimalThreshold:
    def test_finds_reasonable_threshold(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        threshold = compute_optimal_threshold(y_true, y_scores)
        assert 0.2 < threshold < 0.8

    def test_single_class(self):
        assert compute_optimal_threshold([0, 0], [0.1, 0.2]) == 0.5


class TestMetricsReport:
    def test_build_report(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        report = build_metrics_report("test_method", y_true, y_scores)
        assert report.method_name == "test_method"
        assert report.auroc == 1.0
        assert report.f1 > 0

    def test_json_roundtrip(self):
        report = build_metrics_report(
            "test", [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            report.to_json(path)
            loaded = MetricsReport.from_json(path)
            assert loaded.method_name == report.method_name
            assert loaded.auroc == report.auroc
            assert loaded.y_true == report.y_true
            assert loaded.y_scores == report.y_scores
        finally:
            os.unlink(path)
