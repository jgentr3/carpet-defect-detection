"""Gabor filter bank for texture analysis."""

from typing import List, Optional

import cv2
import numpy as np


class GaborFilterBank:
    """Bank of Gabor filters at multiple orientations and frequencies.

    Used for carpet texture analysis — anomalies disrupt the expected
    texture pattern, producing abnormal filter responses.
    """

    def __init__(
        self,
        orientations: List[float] = None,
        frequencies: List[float] = None,
        sigma: float = 4.0,
        kernel_size: int = 31,
    ):
        self.orientations = orientations or [0, 45, 90, 135]
        self.frequencies = frequencies or [0.1, 0.2, 0.4]
        self.sigma = sigma
        self.kernel_size = kernel_size
        self.kernels = self._build_kernels()

    def _build_kernels(self) -> List[np.ndarray]:
        """Build all Gabor kernels for each orientation/frequency pair."""
        kernels = []
        for theta_deg in self.orientations:
            theta = np.deg2rad(theta_deg)
            for freq in self.frequencies:
                lambd = 1.0 / freq  # Wavelength
                kernel = cv2.getGaborKernel(
                    ksize=(self.kernel_size, self.kernel_size),
                    sigma=self.sigma,
                    theta=theta,
                    lambd=lambd,
                    gamma=0.5,
                    psi=0,
                    ktype=cv2.CV_32F,
                )
                kernels.append(kernel)
        return kernels

    def apply(self, image: np.ndarray) -> List[np.ndarray]:
        """Apply all Gabor filters to an image.

        Args:
            image: Grayscale image (H, W) or BGR image (H, W, 3).

        Returns:
            List of filter response maps, one per kernel.
        """
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        gray = gray.astype(np.float32) / 255.0 if gray.max() > 1 else gray.astype(np.float32)

        responses = []
        for kernel in self.kernels:
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            responses.append(filtered)
        return responses

    def compute_energy_map(self, image: np.ndarray) -> np.ndarray:
        """Compute a single energy map by aggregating all filter responses.

        The energy map highlights regions where texture deviates from normal.
        Higher values indicate stronger texture response (potential anomalies
        are detected by comparing against a learned normal distribution).
        """
        responses = self.apply(image)
        # Sum of squared responses across all filters
        energy = np.zeros_like(responses[0])
        for resp in responses:
            energy += resp ** 2
        return energy

    def get_kernel_visualizations(self) -> List[np.ndarray]:
        """Return kernels normalized for visualization."""
        vis = []
        for k in self.kernels:
            normed = (k - k.min()) / (k.max() - k.min() + 1e-8)
            vis.append((normed * 255).astype(np.uint8))
        return vis
