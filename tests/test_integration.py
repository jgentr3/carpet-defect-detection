"""Integration tests: end-to-end pipeline with synthetic data."""

import os
import tempfile
import shutil

import pytest

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.utils.metrics import MetricsReport


@pytest.fixture(scope="module")
def integration_env():
    """Set up a temporary environment with synthetic data."""
    tmpdir = tempfile.mkdtemp()
    raw_dir = os.path.join(tmpdir, "raw")
    result = generate_synthetic_dataset(raw_dir, num_good=30, num_defect=8, image_size=64, seed=42)

    config = load_config("config.yaml")
    config["data"]["raw_dir"] = raw_dir
    config["data"]["splits_dir"] = result["splits_dir"]
    config["results"]["metrics_dir"] = os.path.join(tmpdir, "metrics")
    config["results"]["models_dir"] = os.path.join(tmpdir, "models")
    config["results"]["visualizations_dir"] = os.path.join(tmpdir, "vis")
    config["results"]["reports_dir"] = os.path.join(tmpdir, "reports")

    yield tmpdir, result, config
    shutil.rmtree(tmpdir, ignore_errors=True)


class TestGaborIntegration:
    def test_gabor_end_to_end(self, integration_env):
        tmpdir, result, config = integration_env
        from src.methods.gabor.detector import GaborDefectDetector
        detector = GaborDefectDetector(config)
        report = detector.evaluate(result["good_dir"], result["defect_dir"])

        assert isinstance(report, MetricsReport)
        assert report.method_name == "gabor"
        assert 0.0 <= report.auroc <= 1.0
        assert len(report.y_true) == 38

        metrics_path = os.path.join(config["results"]["metrics_dir"], "gabor_results.json")
        report.to_json(metrics_path)
        assert os.path.exists(metrics_path)


@pytest.mark.slow
class TestRDIntegration:
    def test_rd_end_to_end(self, integration_env):
        tmpdir, result, config = integration_env
        from src.methods.reverse_distillation.trainer import RDTrainer
        from src.methods.reverse_distillation.inference import RDInference

        trainer = RDTrainer(config)
        checkpoint = trainer.train(max_epochs=1)
        assert checkpoint is not None

        inference = RDInference(config, checkpoint=checkpoint)
        report = inference.evaluate()

        assert isinstance(report, MetricsReport)
        assert report.method_name == "reverse_distillation"
        assert len(report.y_true) > 0

        report.to_json(os.path.join(config["results"]["metrics_dir"], "rd_results.json"))


@pytest.mark.slow
class TestPatchCoreIntegration:
    def test_patchcore_end_to_end(self, integration_env):
        tmpdir, result, config = integration_env
        from src.methods.patchcore.detector import PatchCoreDetector

        detector = PatchCoreDetector(config)
        report = detector.train_and_evaluate()

        assert isinstance(report, MetricsReport)
        assert report.method_name == "patchcore"
        assert len(report.y_true) > 0

        report.to_json(os.path.join(config["results"]["metrics_dir"], "patchcore_results.json"))


class TestComparisonIntegration:
    def test_comparison_with_gabor_only(self, integration_env):
        """Test comparison works with at least one method's results."""
        tmpdir, result, config = integration_env
        from src.utils.comparison import MethodComparator
        from src.utils.report_generator import generate_phase1_report

        metrics_dir = config["results"]["metrics_dir"]
        comparator = MethodComparator(metrics_dir)
        comparator.load_all()

        # Should have at least gabor from earlier test
        if comparator.reports:
            df = comparator.to_dataframe()
            assert len(df) >= 1

            report_path = os.path.join(config["results"]["reports_dir"], "test_report.md")
            content = generate_phase1_report(
                metrics_dir, report_path, config["results"]["visualizations_dir"]
            )
            assert os.path.exists(report_path)
            assert "Phase 1 Evaluation Report" in content
