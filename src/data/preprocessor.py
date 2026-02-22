"""Image preprocessing for carpet defect detection."""

from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
from torchvision import transforms


class Preprocessor:
    """Handles image resizing, normalization, and patch extraction."""

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config.get("data", {})
        pre_cfg = config.get("preprocessing", {})

        self.patch_size = data_cfg.get("patch_size", 512)
        self.image_size = data_cfg.get("image_size", 256)
        self.mean = pre_cfg.get("normalize_mean", [0.485, 0.456, 0.406])
        self.std = pre_cfg.get("normalize_std", [0.229, 0.224, 0.225])

    def resize(self, image: np.ndarray, size: Optional[int] = None) -> np.ndarray:
        """Resize image to square dimensions."""
        target = size or self.patch_size
        return cv2.resize(image, (target, target), interpolation=cv2.INTER_AREA)

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] float range."""
        return image.astype(np.float32) / 255.0

    def extract_patches(
        self, image: np.ndarray, patch_size: Optional[int] = None, stride: Optional[int] = None
    ) -> List[np.ndarray]:
        """Extract non-overlapping patches from an image."""
        ps = patch_size or self.patch_size
        st = stride or ps
        h, w = image.shape[:2]
        patches = []
        for y in range(0, h - ps + 1, st):
            for x in range(0, w - ps + 1, st):
                patches.append(image[y : y + ps, x : x + ps])
        return patches

    def get_transform(self, augment: bool = False) -> transforms.Compose:
        """Get torchvision transform pipeline."""
        t = [
            transforms.Resize((self.patch_size, self.patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ]
        if augment:
            aug_cfg = self.config.get("augmentation", {})
            aug_transforms = []
            if aug_cfg.get("horizontal_flip", False):
                aug_transforms.append(transforms.RandomHorizontalFlip())
            if aug_cfg.get("vertical_flip", False):
                aug_transforms.append(transforms.RandomVerticalFlip())
            degrees = aug_cfg.get("rotation_degrees", 0)
            if degrees:
                aug_transforms.append(transforms.RandomRotation(degrees))
            t = [transforms.Resize((self.patch_size, self.patch_size))] + aug_transforms + t[1:]
        return transforms.Compose(t)

    def preprocess_image(self, image_path: str, size: Optional[int] = None) -> np.ndarray:
        """Load and preprocess a single image."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.resize(img, size)
        return img

    def batch_preprocess(
        self, input_dir: str, output_dir: str, size: Optional[int] = None
    ) -> List[str]:
        """Preprocess all images in a directory and save to output."""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved = []
        for img_file in sorted(input_path.iterdir()):
            if img_file.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
                img = self.preprocess_image(str(img_file), size)
                out_file = output_path / img_file.name
                cv2.imwrite(str(out_file), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                saved.append(str(out_file))
        return saved
