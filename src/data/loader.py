"""Data loading utilities for carpet defect detection."""

import os
from pathlib import Path
from typing import Tuple, Optional, List

import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_device(config: dict) -> torch.device:
    """Get compute device from config."""
    device_cfg = config.get("hardware", {}).get("device", "auto")
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


class CarpetDataset(Dataset):
    """PyTorch Dataset for carpet images.

    Loads images from good/ and defects/ directories.
    Labels: 0 = good, 1 = defect.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        config: Optional[dict] = None,
        transform: Optional[transforms.Compose] = None,
        file_list: Optional[List[str]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.config = config or {}
        self.transform = transform or self._default_transform()
        self.samples: List[Tuple[str, int]] = []

        if file_list is not None:
            self._load_from_file_list(file_list)
        else:
            self._scan_directories()

    def _default_transform(self) -> transforms.Compose:
        size = self.config.get("data", {}).get("patch_size", 512)
        pre = self.config.get("preprocessing", {})
        mean = pre.get("normalize_mean", [0.485, 0.456, 0.406])
        std = pre.get("normalize_std", [0.229, 0.224, 0.225])
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def _scan_directories(self):
        good_dir = self.root_dir / self.config.get("data", {}).get("good_dir", "good")
        defect_dir = self.root_dir / self.config.get("data", {}).get("defect_dir", "defects")

        if good_dir.exists():
            for img_path in sorted(good_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
                    self.samples.append((str(img_path), 0))

        if defect_dir.exists():
            for img_path in sorted(defect_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
                    self.samples.append((str(img_path), 1))

    def _load_from_file_list(self, file_list: List[str]):
        for line in file_list:
            line = line.strip()
            if not line:
                continue
            path = str(self.root_dir / line)
            label = 1 if "defect" in line.lower() else 0
            self.samples.append((path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, label


def load_split_file(split_path: str) -> List[str]:
    """Load a train/test split file (one filename per line)."""
    with open(split_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def create_dataloaders(
    config: dict,
    batch_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders from config."""
    data_cfg = config.get("data", {})
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    bs = batch_size or data_cfg.get("batch_size", 8)
    num_workers = data_cfg.get("num_workers", 0)

    train_file = os.path.join(splits_dir, "train.txt")
    test_file = os.path.join(splits_dir, "test.txt")

    train_list = load_split_file(train_file)
    test_list = load_split_file(test_file)

    train_ds = CarpetDataset(root_dir=raw_dir, split="train", config=config, file_list=train_list)
    test_ds = CarpetDataset(root_dir=raw_dir, split="test", config=config, file_list=test_list)

    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers)
    test_dl = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=num_workers)

    return train_dl, test_dl
