"""Comparison framework for evaluating detection methods side by side."""

import json
import os
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from src.utils.metrics import MetricsReport
from src.utils.visualization import save_figure


class MethodComparator:
    """Load and compare results from multiple detection methods."""

    def __init__(self, metrics_dir: str = "results/metrics"):
        self.metrics_dir = Path(metrics_dir)
        self.reports: Dict[str, MetricsReport] = {}

    def load_all(self) -> Dict[str, MetricsReport]:
        """Load all *_results.json files from metrics directory."""
        if not self.metrics_dir.exists():
            return {}

        for json_file in sorted(self.metrics_dir.glob("*_results.json")):
            try:
                report = MetricsReport.from_json(str(json_file))
                self.reports[report.method_name] = report
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not load {json_file}: {e}")

        return self.reports

    def load_report(self, path: str) -> MetricsReport:
        """Load a single report and add to comparison."""
        report = MetricsReport.from_json(path)
        self.reports[report.method_name] = report
        return report

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all reports to a comparison DataFrame."""
        rows = []
        for name, report in self.reports.items():
            rows.append({
                "Method": name,
                "AUROC": report.auroc,
                "Precision": report.precision,
                "Recall": report.recall,
                "F1": report.f1,
                "Threshold": report.threshold,
                "N_samples": len(report.y_true),
            })
        return pd.DataFrame(rows)

    def rank_methods(self, metric: str = "auroc") -> List[str]:
        """Rank methods by a given metric (descending)."""
        df = self.to_dataframe()
        if df.empty:
            return []
        col = metric.upper() if metric.upper() in df.columns else metric.capitalize()
        return df.sort_values(col, ascending=False)["Method"].tolist()

    def plot_roc_curves(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot overlaid ROC curves for all methods."""
        fig, ax = plt.subplots(figsize=(8, 6))

        for name, report in self.reports.items():
            y_true = np.array(report.y_true)
            y_scores = np.array(report.y_scores)
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            ax.plot(fpr, tpr, label=f"{name} (AUROC={report.auroc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — Method Comparison")
        ax.legend(loc="lower right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        plt.tight_layout()

        if save_path:
            save_figure(fig, save_path)
        return fig

    def plot_comparison_bar_chart(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot bar chart comparing metrics across methods."""
        df = self.to_dataframe()
        if df.empty:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return fig

        metrics = ["AUROC", "Precision", "Recall", "F1"]
        x = np.arange(len(df))
        width = 0.2

        fig, ax = plt.subplots(figsize=(10, 6))
        for i, metric in enumerate(metrics):
            ax.bar(x + i * width, df[metric], width, label=metric)

        ax.set_xlabel("Method")
        ax.set_ylabel("Score")
        ax.set_title("Method Comparison — Key Metrics")
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(df["Method"])
        ax.legend()
        ax.set_ylim([0, 1.1])
        plt.tight_layout()

        if save_path:
            save_figure(fig, save_path)
        return fig
