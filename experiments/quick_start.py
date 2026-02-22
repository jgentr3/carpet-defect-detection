"""Quick start: generate data, run all methods, produce comparison report."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_config
from src.data.synthetic import generate_synthetic_dataset


def main():
    parser = argparse.ArgumentParser(description="Quick start: full pipeline in one command")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic data first")
    parser.add_argument("--epochs", type=int, default=5, help="RD training epochs")
    parser.add_argument("--num-good", type=int, default=100, help="Number of good images")
    parser.add_argument("--num-defect", type=int, default=20, help="Number of defect images")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    results_cfg = config.get("results", {})

    raw_dir = data_cfg.get("raw_dir", "data/raw")
    good_dir = os.path.join(raw_dir, data_cfg.get("good_dir", "good"))
    defect_dir = os.path.join(raw_dir, data_cfg.get("defect_dir", "defects"))
    metrics_dir = results_cfg.get("metrics_dir", "results/metrics")
    vis_dir = results_cfg.get("visualizations_dir", "results/visualizations")

    # Step 1: Generate synthetic data if needed
    if args.synthetic or not os.path.exists(good_dir) or len(os.listdir(good_dir)) == 0:
        print("=" * 60)
        print("STEP 1: Generating synthetic dataset")
        print("=" * 60)
        generate_synthetic_dataset(raw_dir, num_good=args.num_good, num_defect=args.num_defect)

    os.makedirs(metrics_dir, exist_ok=True)

    # Step 2: Gabor baseline
    print("\n" + "=" * 60)
    print("STEP 2: Running Gabor Baseline")
    print("=" * 60)
    from src.methods.gabor.detector import GaborDefectDetector
    gabor = GaborDefectDetector(config)
    gabor_report = gabor.evaluate(good_dir, defect_dir)
    gabor_report.to_json(os.path.join(metrics_dir, "gabor_results.json"))
    print(f"  AUROC: {gabor_report.auroc:.4f}, F1: {gabor_report.f1:.4f}")

    # Step 3: Reverse Distillation
    print("\n" + "=" * 60)
    print(f"STEP 3: Training Reverse Distillation ({args.epochs} epochs)")
    print("=" * 60)
    from src.methods.reverse_distillation.trainer import RDTrainer
    from src.methods.reverse_distillation.inference import RDInference
    rd_trainer = RDTrainer(config)
    checkpoint = rd_trainer.train(max_epochs=args.epochs)
    rd_inference = RDInference(config, checkpoint=checkpoint)
    rd_report = rd_inference.evaluate()
    rd_report.to_json(os.path.join(metrics_dir, "rd_results.json"))
    print(f"  AUROC: {rd_report.auroc:.4f}, F1: {rd_report.f1:.4f}")

    # Step 4: PatchCore
    print("\n" + "=" * 60)
    print("STEP 4: Running PatchCore")
    print("=" * 60)
    from src.methods.patchcore.detector import PatchCoreDetector
    pc = PatchCoreDetector(config)
    pc_report = pc.train_and_evaluate()
    pc_report.to_json(os.path.join(metrics_dir, "patchcore_results.json"))
    print(f"  AUROC: {pc_report.auroc:.4f}, F1: {pc_report.f1:.4f}")

    # Step 5: Comparison report
    print("\n" + "=" * 60)
    print("STEP 5: Generating Comparison Report")
    print("=" * 60)
    from src.utils.comparison import MethodComparator
    from src.utils.report_generator import generate_phase1_report

    comparator = MethodComparator(metrics_dir)
    comparator.load_all()
    df = comparator.to_dataframe()
    print("\n" + df.to_string(index=False))

    reports_dir = results_cfg.get("reports_dir", "results/reports")
    report_path = os.path.join(reports_dir, "phase1_evaluation.md")
    generate_phase1_report(metrics_dir, report_path, vis_dir)

    print(f"\nReport: {report_path}")
    print(f"Visualizations: {vis_dir}/")
    print("\nDone! Review the report for method recommendations.")


if __name__ == "__main__":
    main()
