"""Tests for PatchCore method."""

import pytest

from src.data.loader import load_config
from src.methods.patchcore.feature_extractor import PatchCoreModel
from src.methods.patchcore.memory_bank import get_memory_bank_stats


@pytest.fixture
def config():
    return load_config("config.yaml")


class TestPatchCoreModel:
    def test_model_creation(self, config):
        pc = PatchCoreModel(config)
        model = pc.get_model()
        assert model is not None

    def test_model_backbone(self, config):
        pc = PatchCoreModel(config)
        assert pc.backbone == "wide_resnet50_2"

    def test_model_layers(self, config):
        pc = PatchCoreModel(config)
        assert "layer2" in pc.layers
        assert "layer3" in pc.layers

    def test_coreset_ratio(self, config):
        pc = PatchCoreModel(config)
        assert pc.coreset_sampling_ratio == 0.1

    def test_num_neighbors(self, config):
        pc = PatchCoreModel(config)
        assert pc.num_neighbors == 9


class TestMemoryBank:
    def test_stats_before_training(self, config):
        pc = PatchCoreModel(config)
        stats = get_memory_bank_stats(pc.get_model())
        assert isinstance(stats, dict)
        assert "has_memory_bank" in stats


class TestPatchCoreDetector:
    def test_detector_creation(self, config):
        from src.methods.patchcore.detector import PatchCoreDetector
        detector = PatchCoreDetector(config)
        assert detector.model is not None
