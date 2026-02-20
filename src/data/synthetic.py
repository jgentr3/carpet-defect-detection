"""Synthetic carpet texture and defect generation."""

import os
from pathlib import Path

import cv2
import numpy as np


def _generate_carpet_texture(size: int = 512, seed: int = None) -> np.ndarray:
    """Generate a synthetic carpet-like texture using layered noise.

    Creates a believable textile pattern by combining:
    - Base color with slight variation
    - Multi-scale Perlin-like noise (via Gaussian-filtered random noise)
    - Directional line pattern to mimic tufting
    """
    if seed is not None:
        np.random.seed(seed)

    # Random base color in warm carpet tones
    base_h = np.random.randint(10, 35)  # Hue: beige/brown range
    base_s = np.random.randint(40, 120)
    base_v = np.random.randint(140, 200)

    # Create base image in HSV
    img = np.full((size, size, 3), [base_h, base_s, base_v], dtype=np.uint8)

    # Add multi-scale noise for texture
    for scale in [3, 7, 15]:
        noise = np.random.randint(-15, 16, (size, size), dtype=np.int16)
        noise = cv2.GaussianBlur(noise.astype(np.float32), (scale * 2 + 1, scale * 2 + 1), scale)
        noise = np.clip(noise, -20, 20).astype(np.int16)
        img[:, :, 2] = np.clip(img[:, :, 2].astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add directional tufting lines
    line_spacing = np.random.randint(4, 8)
    for y in range(0, size, line_spacing):
        shift = np.random.randint(-8, 8)
        img[y, :, 2] = np.clip(img[y, :, 2].astype(np.int16) + shift, 0, 255).astype(np.uint8)

    # Convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_HSV2BGR)
    return img


def _add_defect(image: np.ndarray, seed: int = None) -> np.ndarray:
    """Add a synthetic defect to a carpet texture image.

    Defect types: scratch/line, blob/stain, missing tuft region.
    """
    if seed is not None:
        np.random.seed(seed)

    img = image.copy()
    h, w = img.shape[:2]
    defect_type = np.random.choice(["scratch", "blob", "missing_tuft"])

    if defect_type == "scratch":
        # Long thin line defect
        x1 = np.random.randint(w // 4, 3 * w // 4)
        y1 = np.random.randint(0, h // 4)
        x2 = x1 + np.random.randint(-w // 4, w // 4)
        y2 = np.random.randint(3 * h // 4, h)
        color = (np.random.randint(50, 100),) * 3
        thickness = np.random.randint(2, 6)
        cv2.line(img, (x1, y1), (x2, y2), color, thickness)

    elif defect_type == "blob":
        # Circular stain/discoloration
        cx = np.random.randint(w // 4, 3 * w // 4)
        cy = np.random.randint(h // 4, 3 * h // 4)
        radius = np.random.randint(20, 60)
        overlay = img.copy()
        color = tuple(int(c) for c in np.random.randint(30, 120, 3))
        cv2.circle(overlay, (cx, cy), radius, color, -1)
        alpha = np.random.uniform(0.3, 0.7)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    else:  # missing_tuft
        # Rectangular region with smoothed-out texture
        rx = np.random.randint(w // 4, w // 2)
        ry = np.random.randint(h // 4, h // 2)
        rw = np.random.randint(30, 80)
        rh = np.random.randint(30, 80)
        region = img[ry : ry + rh, rx : rx + rw]
        blurred = cv2.GaussianBlur(region, (21, 21), 10)
        # Darken
        blurred = np.clip(blurred.astype(np.int16) - 30, 0, 255).astype(np.uint8)
        img[ry : ry + rh, rx : rx + rw] = blurred

    return img


def generate_synthetic_dataset(
    output_dir: str,
    num_good: int = 100,
    num_defect: int = 20,
    image_size: int = 512,
    seed: int = 42,
) -> dict:
    """Generate a synthetic carpet dataset with good and defective images.

    Args:
        output_dir: Root output directory (e.g. 'data/raw')
        num_good: Number of good (normal) images to generate
        num_defect: Number of defective images to generate
        image_size: Size of generated images (square)
        seed: Random seed for reproducibility

    Returns:
        Dict with paths to generated images and split files
    """
    out = Path(output_dir)
    good_dir = out / "good"
    defect_dir = out / "defects"
    good_dir.mkdir(parents=True, exist_ok=True)
    defect_dir.mkdir(parents=True, exist_ok=True)

    good_paths = []
    defect_paths = []

    # Generate good images
    for i in range(num_good):
        img = _generate_carpet_texture(image_size, seed=seed + i)
        fname = f"good_{i:04d}.png"
        path = good_dir / fname
        cv2.imwrite(str(path), img)
        good_paths.append(f"good/{fname}")

    # Generate defect images (base texture + defect overlay)
    for i in range(num_defect):
        img = _generate_carpet_texture(image_size, seed=seed + num_good + i)
        img = _add_defect(img, seed=seed + num_good + i + 1000)
        fname = f"defect_{i:04d}.png"
        path = defect_dir / fname
        cv2.imwrite(str(path), img)
        defect_paths.append(f"defects/{fname}")

    # Create train/test splits
    np.random.seed(seed)
    split_ratio = 0.8

    good_indices = np.random.permutation(len(good_paths))
    n_train_good = int(len(good_paths) * split_ratio)
    train_good = [good_paths[i] for i in good_indices[:n_train_good]]
    test_good = [good_paths[i] for i in good_indices[n_train_good:]]

    defect_indices = np.random.permutation(len(defect_paths))
    n_train_defect = int(len(defect_paths) * split_ratio)
    train_defect = [defect_paths[i] for i in defect_indices[:n_train_defect]]
    test_defect = [defect_paths[i] for i in defect_indices[n_train_defect:]]

    train_files = train_good + train_defect
    test_files = test_good + test_defect

    # Save split files
    splits_dir = out.parent / "splits" if "raw" in str(out) else out / "splits"
    # Default to data/splits if output_dir is data/raw
    if str(out).replace("\\", "/").endswith("data/raw"):
        splits_dir = out.parent / "splits"
    else:
        splits_dir = out / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_dir / "train.txt", "w") as f:
        f.write("\n".join(train_files) + "\n")
    with open(splits_dir / "test.txt", "w") as f:
        f.write("\n".join(test_files) + "\n")

    print(f"Generated {num_good} good images in {good_dir}")
    print(f"Generated {num_defect} defect images in {defect_dir}")
    print(f"Train split: {len(train_files)} images ({len(train_good)} good, {len(train_defect)} defect)")
    print(f"Test split: {len(test_files)} images ({len(test_good)} good, {len(test_defect)} defect)")
    print(f"Split files saved to {splits_dir}")

    return {
        "good_dir": str(good_dir),
        "defect_dir": str(defect_dir),
        "splits_dir": str(splits_dir),
        "train_files": train_files,
        "test_files": test_files,
    }
