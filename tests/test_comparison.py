"""Tests for comparison framework."""

import os
import tempfile
import json

import pytest

from src.utils.metrics import MetricsReport, build_metrics_report
from src.utils.comparison import MethodComparator
from src.utils.report_generator import generate_phase1_report


@pytest.fixture
def temp_metrics_dir():
    tmpdir = tempfile.mkdtemp()

    # Create sample results
    r1 = build_metrics_report("gabor", [0, 0, 0, 1, 1, 1], [0.2, 0.3, 0.4, 0.6, 0.7, 0.8])
    r1.to_json(os.path.join(tmpdir, "gabor_results.json"))

    r2 = build_metrics_report("reverse_distillation", [0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    r2.to_json(os.path.join(tmpdir, "rd_results.json"))

    r3 = build_metrics_report("patchcore", [0, 0, 0, 1, 1, 1], [0.15, 0.25, 0.35, 0.7, 0.85, 0.9])
    r3.to_json(os.path.join(tmpdir, "patchcore_results.json"))

    yield tmpdir


class TestMethodComparator:
    def test_load_all(self, temp_metrics_dir):
        comp = MethodComparator(temp_metrics_dir)
        reports = comp.load_all()
        assert len(reports) == 3
        assert "gabor" in reports

    def test_to_dataframe(self, temp_metrics_dir):
        comp = MethodComparator(temp_metrics_dir)
        comp.load_all()
        df = comp.to_dataframe()
        assert len(df) == 3
        assert "AUROC" in df.columns
        assert "Method" in df.columns

    def test_rank_methods(self, temp_metrics_dir):
        comp = MethodComparator(temp_metrics_dir)
        comp.load_all()
        ranking = comp.rank_methods("auroc")
        assert len(ranking) == 3
        # All have AUROC=1.0 with this test data, just check it returns valid ranking
        assert set(ranking) == {"gabor", "reverse_distillation", "patchcore"}

    def test_plot_roc_curves(self, temp_metrics_dir):
        comp = MethodComparator(temp_metrics_dir)
        comp.load_all()
        save_path = os.path.join(temp_metrics_dir, "roc.png")
        fig = comp.plot_roc_curves(save_path)
        assert os.path.exists(save_path)

    def test_plot_bar_chart(self, temp_metrics_dir):
        comp = MethodComparator(temp_metrics_dir)
        comp.load_all()
        save_path = os.path.join(temp_metrics_dir, "bar.png")
        fig = comp.plot_comparison_bar_chart(save_path)
        assert os.path.exists(save_path)


class TestReportGenerator:
    def test_generate_report(self, temp_metrics_dir):
        report_path = os.path.join(temp_metrics_dir, "report.md")
        vis_dir = os.path.join(temp_metrics_dir, "vis")
        content = generate_phase1_report(temp_metrics_dir, report_path, vis_dir)
        assert os.path.exists(report_path)
        assert "Phase 1 Evaluation Report" in content
        assert "reverse_distillation" in content

    def test_report_contains_metrics_table(self, temp_metrics_dir):
        report_path = os.path.join(temp_metrics_dir, "report.md")
        content = generate_phase1_report(temp_metrics_dir, report_path)
        assert "AUROC" in content
        assert "Precision" in content

    def test_empty_metrics_dir(self):
        tmpdir = tempfile.mkdtemp()
        report_path = os.path.join(tmpdir, "report.md")
        content = generate_phase1_report(tmpdir, report_path, None)
        assert "No method results found" in content
