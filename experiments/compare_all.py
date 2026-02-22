"""Compare all detection methods and generate evaluation report."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset
from src.utils.comparison import MethodComparator
from src.utils.report_generator import generate_phase1_report


def run_all_methods(config: dict):
    """Run all three detection methods."""
    data_cfg = config.get("data", {})
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    good_dir = os.path.join(raw_dir, data_cfg.get("good_dir", "good"))
    defect_dir = os.path.join(raw_dir, data_cfg.get("defect_dir", "defects"))
    results_cfg = config.get("results", {})
    metrics_dir = results_cfg.get("metrics_dir", "results/metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    # 1. Gabor
    print("\n=== Running Gabor Baseline ===")
    from src.methods.gabor.detector import GaborDefectDetector
    gabor = GaborDefectDetector(config)
    gabor_report = gabor.evaluate(good_dir, defect_dir)
    gabor_report.to_json(os.path.join(metrics_dir, "gabor_results.json"))
    print(f"Gabor AUROC: {gabor_report.auroc:.4f}")

    # 2. Reverse Distillation
    print("\n=== Running Reverse Distillation ===")
    from src.methods.reverse_distillation.trainer import RDTrainer
    from src.methods.reverse_distillation.inference import RDInference
    rd_trainer = RDTrainer(config)
    checkpoint = rd_trainer.train(max_epochs=5)
    rd_inference = RDInference(config, checkpoint=checkpoint)
    rd_report = rd_inference.evaluate()
    rd_report.to_json(os.path.join(metrics_dir, "rd_results.json"))
    print(f"RD AUROC: {rd_report.auroc:.4f}")

    # 3. PatchCore
    print("\n=== Running PatchCore ===")
    from src.methods.patchcore.detector import PatchCoreDetector
    pc = PatchCoreDetector(config)
    pc_report = pc.train_and_evaluate()
    pc_report.to_json(os.path.join(metrics_dir, "patchcore_results.json"))
    print(f"PatchCore AUROC: {pc_report.auroc:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Compare all detection methods")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--run-all", action="store_true", help="Run all methods before comparing")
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

    if args.run_all:
        run_all_methods(config)

    # Compare
    metrics_dir = results_cfg.get("metrics_dir", "results/metrics")
    vis_dir = results_cfg.get("visualizations_dir", "results/visualizations")
    reports_dir = results_cfg.get("reports_dir", "results/reports")

    comparator = MethodComparator(metrics_dir)
    comparator.load_all()

    if not comparator.reports:
        print("No results found. Run with --run-all or run individual experiments first.")
        return

    # Print comparison table
    df = comparator.to_dataframe()
    print("\n" + "=" * 60)
    print("METHOD COMPARISON")
    print("=" * 60)
    print(df.to_string(index=False))
    print()

    ranking = comparator.rank_methods("auroc")
    print(f"Best method by AUROC: {ranking[0]}")

    # Generate report
    report_path = os.path.join(reports_dir, "phase1_evaluation.md")
    generate_phase1_report(metrics_dir, report_path, vis_dir)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
