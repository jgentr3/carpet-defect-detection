"""Validate and prepare raw carpet images for training."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config
from src.data.preprocessor import Preprocessor
from src.analysis.data_quality import DataQualityChecker


def main():
    parser = argparse.ArgumentParser(description="Prepare raw carpet images for training")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--input-dir", default=None, help="Override input directory")
    parser.add_argument("--patch-size", type=int, default=None, help="Override patch size")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    results_cfg = config.get("results", {})

    raw_dir = args.input_dir or data_cfg.get("raw_dir", "data/raw")
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    patch_size = args.patch_size or data_cfg.get("patch_size", 512)

    good_dir = os.path.join(raw_dir, data_cfg.get("good_dir", "good"))
    defect_dir = os.path.join(raw_dir, data_cfg.get("defect_dir", "defects"))

    # Validate directories exist
    if not os.path.exists(good_dir):
        print(f"Error: Good images directory not found: {good_dir}")
        print("Place normal carpet images in this directory before running.")
        sys.exit(1)

    good_count = len([f for f in os.listdir(good_dir) if not f.startswith(".")])
    defect_count = 0
    if os.path.exists(defect_dir):
        defect_count = len([f for f in os.listdir(defect_dir) if not f.startswith(".")])

    print(f"Found {good_count} good images, {defect_count} defect images")

    if good_count < 10:
        print("Warning: Very few good images. Recommend at least 30 for meaningful results.")

    # Run quality check
    print("\nRunning data quality analysis...")
    checker = DataQualityChecker(raw_dir)
    report = checker.run(
        save_path=os.path.join(results_cfg.get("reports_dir", "results/reports"), "data_quality.json")
    )

    print(f"  Total images: {report['total_images']}")
    res = report.get("resolution", {})
    if res.get("count", 0) > 0:
        print(f"  Resolution: {res['width_min']}x{res['height_min']} to {res['width_max']}x{res['height_max']}")
    blur = report.get("blur", {})
    if blur.get("num_potentially_blurry", 0) > 0:
        print(f"  Warning: {blur['num_potentially_blurry']} potentially blurry images detected")

    # Preprocess images
    print(f"\nPreprocessing to {patch_size}x{patch_size}...")
    preprocessor = Preprocessor(config)

    good_processed_dir = os.path.join(processed_dir, "good")
    defect_processed_dir = os.path.join(processed_dir, "defects")

    saved_good = preprocessor.batch_preprocess(good_dir, good_processed_dir, size=patch_size)
    print(f"  Processed {len(saved_good)} good images -> {good_processed_dir}")

    if os.path.exists(defect_dir) and defect_count > 0:
        saved_defect = preprocessor.batch_preprocess(defect_dir, defect_processed_dir, size=patch_size)
        print(f"  Processed {len(saved_defect)} defect images -> {defect_processed_dir}")

    # Create train/test splits
    print("\nCreating train/test splits...")
    import numpy as np
    np.random.seed(42)
    split_ratio = data_cfg.get("train_split", 0.8)

    good_files = sorted([f"good/{f}" for f in os.listdir(good_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))])
    defect_files = sorted([f"defects/{f}" for f in os.listdir(defect_dir)
                          if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))]) \
                   if os.path.exists(defect_dir) else []

    good_idx = np.random.permutation(len(good_files))
    n_train_good = int(len(good_files) * split_ratio)
    train_files = [good_files[i] for i in good_idx[:n_train_good]]
    test_files = [good_files[i] for i in good_idx[n_train_good:]]

    if defect_files:
        defect_idx = np.random.permutation(len(defect_files))
        n_train_defect = int(len(defect_files) * split_ratio)
        train_files += [defect_files[i] for i in defect_idx[:n_train_defect]]
        test_files += [defect_files[i] for i in defect_idx[n_train_defect:]]

    os.makedirs(splits_dir, exist_ok=True)
    with open(os.path.join(splits_dir, "train.txt"), "w") as f:
        f.write("\n".join(train_files) + "\n")
    with open(os.path.join(splits_dir, "test.txt"), "w") as f:
        f.write("\n".join(test_files) + "\n")

    print(f"  Train: {len(train_files)} images")
    print(f"  Test: {len(test_files)} images")
    print(f"  Splits saved to {splits_dir}")

    print("\nData preparation complete!")


if __name__ == "__main__":
    main()
