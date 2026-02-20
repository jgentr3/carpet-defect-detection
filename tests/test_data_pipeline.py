"""Tests for the data pipeline: synthetic generation, loading, preprocessing."""

import os
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.data.synthetic import generate_synthetic_dataset
from src.data.loader import load_config, CarpetDataset, create_dataloaders, load_split_file
from src.data.preprocessor import Preprocessor
from src.data.augmentation import get_augmentation_transforms, augment_cv2
from src.analysis.data_quality import DataQualityChecker


@pytest.fixture
def temp_dataset():
    """Create a small temporary synthetic dataset."""
    tmpdir = tempfile.mkdtemp()
    raw_dir = os.path.join(tmpdir, "raw")
    result = generate_synthetic_dataset(raw_dir, num_good=30, num_defect=8, image_size=64, seed=42)
    yield tmpdir, result
    shutil.rmtree(tmpdir)


@pytest.fixture
def config():
    return load_config("config.yaml")


class TestSyntheticGeneration:
    def test_generates_correct_counts(self, temp_dataset):
        tmpdir, result = temp_dataset
        good_dir = result["good_dir"]
        defect_dir = result["defect_dir"]
        assert len(os.listdir(good_dir)) == 30
        assert len(os.listdir(defect_dir)) == 8

    def test_creates_split_files(self, temp_dataset):
        tmpdir, result = temp_dataset
        splits_dir = result["splits_dir"]
        assert os.path.exists(os.path.join(splits_dir, "train.txt"))
        assert os.path.exists(os.path.join(splits_dir, "test.txt"))

    def test_split_sizes(self, temp_dataset):
        tmpdir, result = temp_dataset
        assert len(result["train_files"]) > 0
        assert len(result["test_files"]) > 0
        assert len(result["train_files"]) + len(result["test_files"]) == 38

    def test_images_are_valid(self, temp_dataset):
        tmpdir, result = temp_dataset
        import cv2
        img_path = os.path.join(result["good_dir"], "good_0000.png")
        img = cv2.imread(img_path)
        assert img is not None
        assert img.shape == (64, 64, 3)


class TestCarpetDataset:
    def test_scan_directories(self, temp_dataset, config):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        ds = CarpetDataset(root_dir=raw_dir, config=config)
        assert len(ds) == 38  # 30 good + 8 defect

    def test_file_list_loading(self, temp_dataset, config):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        file_list = result["train_files"]
        ds = CarpetDataset(root_dir=raw_dir, config=config, file_list=file_list)
        assert len(ds) == len(file_list)

    def test_getitem_returns_tensor(self, temp_dataset, config):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        ds = CarpetDataset(root_dir=raw_dir, config=config)
        img, label = ds[0]
        assert img.shape[0] == 3  # Channels
        assert label in (0, 1)


class TestDataloaders:
    def test_create_dataloaders(self, temp_dataset, config):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        splits_dir = result["splits_dir"]
        config["data"]["raw_dir"] = raw_dir
        config["data"]["splits_dir"] = splits_dir
        train_dl, test_dl = create_dataloaders(config, batch_size=4)
        batch = next(iter(train_dl))
        assert batch[0].ndim == 4  # (B, C, H, W)


class TestPreprocessor:
    def test_resize(self, config):
        prep = Preprocessor(config)
        img = np.random.randint(0, 255, (1024, 768, 3), dtype=np.uint8)
        resized = prep.resize(img, 512)
        assert resized.shape == (512, 512, 3)

    def test_extract_patches(self, config):
        prep = Preprocessor(config)
        img = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
        patches = prep.extract_patches(img, patch_size=512)
        assert len(patches) == 4
        assert patches[0].shape == (512, 512, 3)

    def test_normalize(self, config):
        prep = Preprocessor(config)
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        normed = prep.normalize(img)
        assert normed.dtype == np.float32
        assert 0.0 <= normed.max() <= 1.0


class TestAugmentation:
    def test_get_augmentation_transforms(self, config):
        aug = get_augmentation_transforms(config)
        assert aug is not None

    def test_augment_cv2(self):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        augmented = augment_cv2(img)
        assert len(augmented) == 5  # h_flip + v_flip + 3 rotations


class TestDataQuality:
    def test_quality_check(self, temp_dataset):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        checker = DataQualityChecker(raw_dir)
        report = checker.run()
        assert report["total_images"] == 38
        assert "resolution" in report
        assert "brightness" in report
        assert "blur" in report

    def test_quality_check_saves_json(self, temp_dataset):
        tmpdir, result = temp_dataset
        raw_dir = str(Path(result["good_dir"]).parent)
        save_path = os.path.join(tmpdir, "quality_report.json")
        checker = DataQualityChecker(raw_dir)
        checker.run(save_path=save_path)
        assert os.path.exists(save_path)
