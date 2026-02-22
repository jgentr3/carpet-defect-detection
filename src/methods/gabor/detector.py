"""Gabor-based defect detection for carpet images."""

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.methods.gabor.filter_bank import GaborFilterBank
from src.methods.gabor.optimizer import optimize_threshold
from src.utils.metrics import MetricsReport, build_metrics_report


class GaborDefectDetector:
    """Detect carpet defects using Gabor filter energy analysis.

    Approach:
    1. Apply Gabor filter bank to compute energy map
    2. Use mean energy as anomaly score (higher = more anomalous)
    3. Threshold score to classify as good/defect
    """

    def __init__(self, config: dict):
        gabor_cfg = config.get("gabor", {})
        self.filter_bank = GaborFilterBank(
            orientations=gabor_cfg.get("orientations", [0, 45, 90, 135]),
            frequencies=gabor_cfg.get("frequencies", [0.1, 0.2, 0.4]),
            sigma=gabor_cfg.get("sigma", 4.0),
            kernel_size=gabor_cfg.get("kernel_size", 31),
        )
        self.threshold = None
        self.config = config

    def compute_score(self, image: np.ndarray) -> float:
        """Compute anomaly score for a single image."""
        energy_map = self.filter_bank.compute_energy_map(image)
        return float(np.mean(energy_map))

    def detect(self, image: np.ndarray) -> dict:
        """Detect defects in a single image.

        Returns dict with is_defect, score, and energy_map.
        """
        energy_map = self.filter_bank.compute_energy_map(image)
        score = float(np.mean(energy_map))
        is_defect = score >= self.threshold if self.threshold is not None else False
        return {
            "is_defect": is_defect,
            "score": score,
            "energy_map": energy_map,
        }

    def _load_images(self, directory: str) -> List[np.ndarray]:
        """Load all images from a directory."""
        images = []
        dir_path = Path(directory)
        if not dir_path.exists():
            return images
        for img_path in sorted(dir_path.iterdir()):
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff"):
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append(img)
        return images

    def evaluate(self, good_dir: str, defect_dir: str) -> MetricsReport:
        """Evaluate detector on good and defect image directories.

        1. Compute scores for all images
        2. Optimize threshold
        3. Return MetricsReport
        """
        good_images = self._load_images(good_dir)
        defect_images = self._load_images(defect_dir)

        good_scores = [self.compute_score(img) for img in good_images]
        defect_scores = [self.compute_score(img) for img in defect_images]

        # Optimize threshold
        num_steps = self.config.get("gabor", {}).get("threshold_search_steps", 50)
        self.threshold, _ = optimize_threshold(good_scores, defect_scores, num_steps)

        # Build metrics
        y_true = [0] * len(good_scores) + [1] * len(defect_scores)
        y_scores = good_scores + defect_scores

        return build_metrics_report("gabor", y_true, y_scores, self.threshold)
