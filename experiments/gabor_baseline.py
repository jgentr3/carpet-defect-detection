"""Run Gabor filter baseline experiment."""

import argparse
import os
import sys

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.methods.gabor.detector import GaborDefectDetector
from src.utils.visualization import plot_image_grid, save_figure

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve


def main():
    parser = argparse.ArgumentParser(description="Gabor filter baseline experiment")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    results_cfg = config.get("results", {})

    raw_dir = data_cfg.get("raw_dir", "data/raw")
    good_dir = os.path.join(raw_dir, data_cfg.get("good_dir", "good"))
    defect_dir = os.path.join(raw_dir, data_cfg.get("defect_dir", "defects"))

    # Generate synthetic data if not present
    if not os.path.exists(good_dir) or len(os.listdir(good_dir)) == 0:
        print("Generating synthetic dataset...")
        syn_cfg = config.get("synthetic", {})
        generate_synthetic_dataset(
            raw_dir,
            num_good=syn_cfg.get("num_good", 100),
            num_defect=syn_cfg.get("num_defect", 20),
        )

    # Run evaluation
    print("Running Gabor baseline evaluation...")
    detector = GaborDefectDetector(config)
    report = detector.evaluate(good_dir, defect_dir)

    # Save metrics
    metrics_dir = results_cfg.get("metrics_dir", "results/metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    report.to_json(os.path.join(metrics_dir, "gabor_results.json"))
    print(f"AUROC: {report.auroc:.4f}")
    print(f"Precision: {report.precision:.4f}")
    print(f"Recall: {report.recall:.4f}")
    print(f"F1: {report.f1:.4f}")
    print(f"Threshold: {report.threshold:.6f}")

    # Save visualizations
    vis_dir = results_cfg.get("visualizations_dir", "results/visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # 1. Filter kernel visualization
    kernel_vis = detector.filter_bank.get_kernel_visualizations()
    titles = [
        f"{o}°, f={f}"
        for o in detector.filter_bank.orientations
        for f in detector.filter_bank.frequencies
    ]
    fig = plot_image_grid(kernel_vis, titles=titles, cols=len(detector.filter_bank.frequencies))
    save_figure(fig, os.path.join(vis_dir, "gabor_kernels.png"))

    # 2. Energy map examples
    sample_good = cv2.imread(os.path.join(good_dir, sorted(os.listdir(good_dir))[0]))
    sample_defect = cv2.imread(os.path.join(defect_dir, sorted(os.listdir(defect_dir))[0]))

    good_energy = detector.filter_bank.compute_energy_map(sample_good)
    defect_energy = detector.filter_bank.compute_energy_map(sample_defect)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0][0].imshow(cv2.cvtColor(sample_good, cv2.COLOR_BGR2RGB))
    axes[0][0].set_title("Good sample")
    axes[0][1].imshow(good_energy, cmap="hot")
    axes[0][1].set_title(f"Good energy (score={np.mean(good_energy):.4f})")
    axes[1][0].imshow(cv2.cvtColor(sample_defect, cv2.COLOR_BGR2RGB))
    axes[1][0].set_title("Defect sample")
    axes[1][1].imshow(defect_energy, cmap="hot")
    axes[1][1].set_title(f"Defect energy (score={np.mean(defect_energy):.4f})")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    save_figure(fig, os.path.join(vis_dir, "gabor_energy_maps.png"))

    # 3. ROC curve
    if len(np.unique(report.y_true)) >= 2:
        fpr, tpr, _ = roc_curve(report.y_true, report.y_scores)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f"Gabor (AUROC={report.auroc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — Gabor Baseline")
        ax.legend()
        save_figure(fig, os.path.join(vis_dir, "gabor_roc_curve.png"))

    print(f"\nResults saved to {metrics_dir} and {vis_dir}")


if __name__ == "__main__":
    main()
