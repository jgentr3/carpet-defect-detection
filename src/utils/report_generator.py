"""Report generation for Phase 1 evaluation."""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.utils.comparison import MethodComparator


def generate_phase1_report(
    metrics_dir: str = "results/metrics",
    output_path: str = "results/reports/phase1_evaluation.md",
    vis_dir: Optional[str] = "results/visualizations",
) -> str:
    """Generate a Phase 1 evaluation report in Markdown.

    Args:
        metrics_dir: Directory containing *_results.json files.
        output_path: Where to save the report.
        vis_dir: Directory containing visualization images.

    Returns:
        The report content as a string.
    """
    comparator = MethodComparator(metrics_dir)
    comparator.load_all()

    df = comparator.to_dataframe()
    ranking = comparator.rank_methods("auroc")

    # Generate visualizations
    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        comparator.plot_roc_curves(os.path.join(vis_dir, "comparison_roc_curves.png"))
        comparator.plot_comparison_bar_chart(os.path.join(vis_dir, "comparison_bar_chart.png"))

    # Build report
    lines = [
        "# Phase 1 Evaluation Report",
        "",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Executive Summary",
        "",
    ]

    if ranking:
        best = ranking[0]
        best_report = comparator.reports[best]
        lines.append(
            f"Best performing method: **{best}** with AUROC={best_report.auroc:.4f}, "
            f"F1={best_report.f1:.4f}."
        )
        meets_minimum = best_report.auroc >= 0.70
        lines.append("")
        if meets_minimum:
            lines.append("The minimum viable threshold (70% detection rate) has been **met**.")
        else:
            lines.append("The minimum viable threshold (70% detection rate) has **not been met**.")
        lines.append("")
    else:
        lines.append("No method results found.")
        lines.append("")

    # Metrics table
    lines.append("## Metrics Comparison")
    lines.append("")
    if not df.empty:
        lines.append("| Method | AUROC | Precision | Recall | F1 | Threshold |")
        lines.append("|--------|-------|-----------|--------|----|-----------|")
        for _, row in df.iterrows():
            lines.append(
                f"| {row['Method']} | {row['AUROC']:.4f} | {row['Precision']:.4f} | "
                f"{row['Recall']:.4f} | {row['F1']:.4f} | {row['Threshold']:.4f} |"
            )
        lines.append("")

    # Ranking
    lines.append("## Method Ranking (by AUROC)")
    lines.append("")
    for i, method in enumerate(ranking, 1):
        report = comparator.reports[method]
        lines.append(f"{i}. **{method}** — AUROC: {report.auroc:.4f}")
    lines.append("")

    # Visualizations reference
    lines.append("## Visualizations")
    lines.append("")
    if vis_dir:
        lines.append(f"- ROC Curves: `{vis_dir}/comparison_roc_curves.png`")
        lines.append(f"- Bar Chart: `{vis_dir}/comparison_bar_chart.png`")
        lines.append(f"- Gabor Kernels: `{vis_dir}/gabor_kernels.png`")
        lines.append(f"- Gabor Energy Maps: `{vis_dir}/gabor_energy_maps.png`")
    lines.append("")

    # Recommendation
    lines.append("## Recommendation")
    lines.append("")
    lines.append("*[To be filled based on real-data results]*")
    lines.append("")
    lines.append("---")
    lines.append("*Report generated automatically by carpet-defect-detection POC*")

    content = "\n".join(lines)

    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(content)

    return content
