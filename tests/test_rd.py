"""Tests for Reverse Distillation method."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.methods.reverse_distillation.model import RDModel


@pytest.fixture
def config():
    return load_config("config.yaml")


class TestRDModel:
    def test_model_creation(self, config):
        rd = RDModel(config)
        model = rd.get_model()
        assert model is not None

    def test_model_backbone(self, config):
        rd = RDModel(config)
        assert rd.backbone == "wide_resnet50_2"

    def test_model_layers(self, config):
        rd = RDModel(config)
        assert "layer2" in rd.layers
        assert "layer3" in rd.layers


class TestRDTrainer:
    def test_trainer_creation(self, config):
        from src.methods.reverse_distillation.trainer import RDTrainer
        trainer = RDTrainer(config)
        assert trainer.model is not None

    def test_datamodule_creation(self, config):
        """Test that datamodule can be created from config."""
        from src.methods.reverse_distillation.trainer import RDTrainer
        trainer = RDTrainer(config)
        dm = trainer._create_datamodule()
        assert dm is not None


class TestRDInference:
    def test_inference_creation(self, config):
        from src.methods.reverse_distillation.inference import RDInference
        inference = RDInference(config)
        assert inference.model is not None
