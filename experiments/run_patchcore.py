"""Run PatchCore experiment."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.methods.patchcore.detector import PatchCoreDetector


def main():
    parser = argparse.ArgumentParser(description="PatchCore experiment")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    results_cfg = config.get("results", {})

    raw_dir = data_cfg.get("raw_dir", "data/raw")
    good_dir = os.path.join(raw_dir, data_cfg.get("good_dir", "good"))

    # Generate synthetic data if not present
    if not os.path.exists(good_dir) or len(os.listdir(good_dir)) == 0:
        print("Generating synthetic dataset...")
        syn_cfg = config.get("synthetic", {})
        generate_synthetic_dataset(
            raw_dir,
            num_good=syn_cfg.get("num_good", 100),
            num_defect=syn_cfg.get("num_defect", 20),
        )

    # Run PatchCore
    print("Running PatchCore (memory bank construction + evaluation)...")
    detector = PatchCoreDetector(config)
    report = detector.train_and_evaluate()

    # Save metrics
    metrics_dir = results_cfg.get("metrics_dir", "results/metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    report.to_json(os.path.join(metrics_dir, "patchcore_results.json"))

    print(f"AUROC: {report.auroc:.4f}")
    print(f"Precision: {report.precision:.4f}")
    print(f"Recall: {report.recall:.4f}")
    print(f"F1: {report.f1:.4f}")
    print(f"Threshold: {report.threshold:.6f}")
    print(f"\nResults saved to {metrics_dir}/patchcore_results.json")


if __name__ == "__main__":
    main()
