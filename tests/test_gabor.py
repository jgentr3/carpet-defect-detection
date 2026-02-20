"""Tests for Gabor filter baseline."""

import os
import tempfile
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.methods.gabor.filter_bank import GaborFilterBank
from src.methods.gabor.optimizer import optimize_threshold
from src.methods.gabor.detector import GaborDefectDetector


@pytest.fixture
def config():
    return load_config("config.yaml")


@pytest.fixture
def temp_dataset():
    tmpdir = tempfile.mkdtemp()
    raw_dir = os.path.join(tmpdir, "raw")
    result = generate_synthetic_dataset(raw_dir, num_good=30, num_defect=8, image_size=64, seed=42)
    yield tmpdir, result
    shutil.rmtree(tmpdir)


class TestGaborFilterBank:
    def test_kernel_count(self):
        fb = GaborFilterBank(orientations=[0, 45, 90, 135], frequencies=[0.1, 0.2, 0.4])
        assert len(fb.kernels) == 12  # 4 orientations * 3 frequencies

    def test_apply_returns_responses(self):
        fb = GaborFilterBank()
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        responses = fb.apply(img)
        assert len(responses) == len(fb.kernels)
        assert responses[0].shape == (64, 64)

    def test_apply_with_color_image(self):
        fb = GaborFilterBank()
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        responses = fb.apply(img)
        assert len(responses) == len(fb.kernels)

    def test_energy_map(self):
        fb = GaborFilterBank()
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        energy = fb.compute_energy_map(img)
        assert energy.shape == (64, 64)
        assert energy.min() >= 0

    def test_kernel_visualizations(self):
        fb = GaborFilterBank()
        vis = fb.get_kernel_visualizations()
        assert len(vis) == len(fb.kernels)
        assert vis[0].dtype == np.uint8


class TestOptimizer:
    def test_optimize_threshold(self):
        good_scores = [0.1, 0.15, 0.12, 0.08, 0.11]
        defect_scores = [0.5, 0.6, 0.55, 0.7]
        threshold, f1 = optimize_threshold(good_scores, defect_scores)
        assert 0.1 < threshold < 0.7
        assert f1 > 0

    def test_identical_scores(self):
        good_scores = [0.5, 0.5, 0.5]
        defect_scores = [0.5, 0.5]
        threshold, f1 = optimize_threshold(good_scores, defect_scores)
        assert isinstance(threshold, float)


class TestGaborDetector:
    def test_compute_score(self, config):
        detector = GaborDefectDetector(config)
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        score = detector.compute_score(img)
        assert isinstance(score, float)
        assert score >= 0

    def test_detect(self, config):
        detector = GaborDefectDetector(config)
        detector.threshold = 0.5
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = detector.detect(img)
        assert "is_defect" in result
        assert "score" in result
        assert "energy_map" in result

    def test_evaluate(self, config, temp_dataset):
        tmpdir, result = temp_dataset
        good_dir = result["good_dir"]
        defect_dir = result["defect_dir"]

        detector = GaborDefectDetector(config)
        report = detector.evaluate(good_dir, defect_dir)

        assert report.method_name == "gabor"
        assert 0.0 <= report.auroc <= 1.0
        assert len(report.y_true) == 38
        assert len(report.y_scores) == 38
