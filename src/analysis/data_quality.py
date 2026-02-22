"""Data quality analysis for carpet images."""

import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


class DataQualityChecker:
    """Analyze image dataset quality: resolution, brightness, blur."""

    def __init__(self, image_dir: str):
        self.image_dir = Path(image_dir)
        self.results = {}

    def _get_image_paths(self) -> List[Path]:
        """Collect all image files recursively."""
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        paths = []
        for ext in extensions:
            paths.extend(self.image_dir.rglob(f"*{ext}"))
        return sorted(paths)

    def check_resolutions(self, paths: List[Path]) -> dict:
        """Analyze image resolutions."""
        widths, heights = [], []
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                widths.append(w)
                heights.append(h)
        if not widths:
            return {"count": 0}
        return {
            "count": len(widths),
            "width_min": int(np.min(widths)),
            "width_max": int(np.max(widths)),
            "width_mean": float(np.mean(widths)),
            "height_min": int(np.min(heights)),
            "height_max": int(np.max(heights)),
            "height_mean": float(np.mean(heights)),
        }

    def check_brightness(self, paths: List[Path]) -> dict:
        """Analyze brightness distribution."""
        means = []
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                means.append(float(np.mean(img)))
        if not means:
            return {}
        return {
            "brightness_min": float(np.min(means)),
            "brightness_max": float(np.max(means)),
            "brightness_mean": float(np.mean(means)),
            "brightness_std": float(np.std(means)),
        }

    def check_blur(self, paths: List[Path]) -> dict:
        """Detect potentially blurry images using Laplacian variance."""
        variances = []
        blurry = []
        blur_threshold = 100.0

        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
                variances.append(float(lap_var))
                if lap_var < blur_threshold:
                    blurry.append(str(p.name))

        if not variances:
            return {}
        return {
            "laplacian_var_min": float(np.min(variances)),
            "laplacian_var_max": float(np.max(variances)),
            "laplacian_var_mean": float(np.mean(variances)),
            "num_potentially_blurry": len(blurry),
            "blurry_images": blurry[:10],  # Cap at 10 for readability
        }

    def run(self, save_path: Optional[str] = None) -> dict:
        """Run all quality checks and optionally save report."""
        paths = self._get_image_paths()
        self.results = {
            "image_dir": str(self.image_dir),
            "total_images": len(paths),
            "resolution": self.check_resolutions(paths),
            "brightness": self.check_brightness(paths),
            "blur": self.check_blur(paths),
        }

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(self.results, f, indent=2)

        return self.results
