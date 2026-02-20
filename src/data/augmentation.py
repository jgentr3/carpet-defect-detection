"""Data augmentation for carpet images."""

import cv2
import numpy as np
from torchvision import transforms


def get_augmentation_transforms(config: dict) -> transforms.Compose:
    """Build augmentation pipeline from config."""
    aug_cfg = config.get("augmentation", {})
    t = []
    if aug_cfg.get("horizontal_flip", False):
        t.append(transforms.RandomHorizontalFlip())
    if aug_cfg.get("vertical_flip", False):
        t.append(transforms.RandomVerticalFlip())
    degrees = aug_cfg.get("rotation_degrees", 0)
    if degrees:
        t.append(transforms.RandomRotation(degrees))
    return transforms.Compose(t)


def augment_cv2(image: np.ndarray, flip_h: bool = True, flip_v: bool = True, rotate: bool = True) -> list:
    """Generate augmented versions of an image using OpenCV.

    Returns a list of augmented images (not including the original).
    """
    augmented = []
    if flip_h:
        augmented.append(cv2.flip(image, 1))
    if flip_v:
        augmented.append(cv2.flip(image, 0))
    if rotate:
        for angle in [90, 180, 270]:
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h))
            augmented.append(rotated)
    return augmented
