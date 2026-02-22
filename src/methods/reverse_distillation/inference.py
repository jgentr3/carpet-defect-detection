"""Inference pipeline for Reverse Distillation."""

from typing import List, Optional

import torch
import numpy as np
from anomalib.data import Folder
from anomalib.engine import Engine

from src.methods.reverse_distillation.model import RDModel
from src.utils.metrics import MetricsReport, build_metrics_report
from src.utils.compat import anomalib_windows_compat, register_anomalib_safe_globals


class RDInference:
    """Run inference and evaluation with a trained RD model."""

    def __init__(self, config: dict, checkpoint: Optional[str] = None):
        self.config = config
        self.checkpoint = checkpoint
        self.rd_model = RDModel(config)
        self.model = self.rd_model.get_model()

    def _create_datamodule(self) -> Folder:
        """Create anomalib Folder datamodule."""
        data_cfg = self.config.get("data", {})
        rd_cfg = self.config.get("reverse_distillation", {})
        raw_dir = data_cfg.get("raw_dir", "data/raw")
        batch_size = rd_cfg.get("batch_size", 8)

        return Folder(
            name="carpet",
            root=raw_dir,
            normal_dir="good",
            abnormal_dir="defects",
            normal_split_ratio=0.2,
            train_batch_size=batch_size,
            eval_batch_size=batch_size,
            num_workers=data_cfg.get("num_workers", 0),
            extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tiff"),
        )

    def predict(self, datamodule: Optional[Folder] = None) -> list:
        """Run predictions on test data.

        Returns list of prediction batches from anomalib.
        """
        register_anomalib_safe_globals()
        dm = datamodule or self._create_datamodule()
        results_cfg = self.config.get("results", {})
        models_dir = results_cfg.get("models_dir", "results/models")

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        devices = 1 if torch.cuda.is_available() else "auto"

        engine = Engine(
            default_root_dir=models_dir,
            accelerator=accelerator,
            devices=devices,
            logger=False,
        )

        with anomalib_windows_compat():
            predictions = engine.predict(
                model=self.model,
                datamodule=dm,
                ckpt_path=self.checkpoint,
            )
        return predictions

    def evaluate(self, good_dir: Optional[str] = None, defect_dir: Optional[str] = None) -> MetricsReport:
        """Evaluate model and return MetricsReport.

        Uses anomalib's test pipeline to get predictions, then builds
        our standard MetricsReport for comparison with other methods.
        """
        dm = self._create_datamodule()
        predictions = self.predict(datamodule=dm)

        y_true = []
        y_scores = []

        for batch in predictions:
            # anomalib predictions contain pred_scores and label
            labels = batch.gt_label if hasattr(batch, "gt_label") else batch["gt_label"]
            scores = batch.pred_score if hasattr(batch, "pred_score") else batch["pred_score"]

            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().numpy().flatten()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy().flatten()

            labels = np.atleast_1d(labels)
            scores = np.atleast_1d(scores)

            y_true.extend(labels.astype(int).tolist())
            y_scores.extend(scores.astype(float).tolist())

        return build_metrics_report("reverse_distillation", y_true, y_scores)
