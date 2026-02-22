"""Visualization utilities for carpet defect detection."""

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib
if matplotlib.get_backend() == "agg" or not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_image_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    cols: int = 4,
    figsize: Optional[tuple] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a grid of images."""
    n = len(images)
    rows = (n + cols - 1) // cols
    figsize = figsize or (cols * 3, rows * 3)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        if i < n:
            img = images[i]
            if img.ndim == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            if titles and i < len(titles):
                ax.set_title(titles[i], fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_histogram(
    values: np.ndarray,
    title: str = "Distribution",
    xlabel: str = "Value",
    ylabel: str = "Count",
    bins: int = 50,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a histogram."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins, edgecolor="black", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def save_figure(fig: plt.Figure, path: str, dpi: int = 150):
    """Save a matplotlib figure, creating directories as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
