"""PatchCore-based defect detection for carpet images."""

from typing import Optional

import torch
import numpy as np
from anomalib.data import Folder
from anomalib.engine import Engine

from src.methods.patchcore.feature_extractor import PatchCoreModel
from src.utils.metrics import MetricsReport, build_metrics_report
from src.utils.compat import anomalib_windows_compat, register_anomalib_safe_globals


class PatchCoreDetector:
    """Detect carpet defects using PatchCore memory-bank approach."""

    def __init__(self, config: dict):
        self.config = config
        self.pc_model = PatchCoreModel(config)
        self.model = self.pc_model.get_model()

    def _create_datamodule(self) -> Folder:
        """Create anomalib Folder datamodule from config."""
        data_cfg = self.config.get("data", {})
        raw_dir = data_cfg.get("raw_dir", "data/raw")

        return Folder(
            name="carpet",
            root=raw_dir,
            normal_dir="good",
            abnormal_dir="defects",
            normal_split_ratio=0.2,
            train_batch_size=8,
            eval_batch_size=8,
            num_workers=data_cfg.get("num_workers", 0),
            extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tiff"),
        )

    def train_and_evaluate(self) -> MetricsReport:
        """Train PatchCore (single epoch) and evaluate.

        PatchCore builds its memory bank in a single forward pass,
        so max_epochs=1 is sufficient.
        """
        results_cfg = self.config.get("results", {})
        models_dir = results_cfg.get("models_dir", "results/models")

        datamodule = self._create_datamodule()

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        devices = 1 if torch.cuda.is_available() else "auto"

        engine = Engine(
            default_root_dir=models_dir,
            max_epochs=1,
            accelerator=accelerator,
            devices=devices,
            logger=False,
        )

        # Train (build memory bank)
        with anomalib_windows_compat():
            engine.fit(model=self.model, datamodule=datamodule)

        # Find checkpoint
        from pathlib import Path
        import os
        ckpt_dir = Path(models_dir)
        ckpt_files = list(ckpt_dir.rglob("*.ckpt"))
        checkpoint = str(sorted(ckpt_files, key=os.path.getmtime)[-1]) if ckpt_files else None

        # Predict
        register_anomalib_safe_globals()
        with anomalib_windows_compat():
            predictions = engine.predict(
                model=self.model,
                datamodule=datamodule,
                ckpt_path=checkpoint,
            )

        return self._predictions_to_report(predictions)

    def evaluate(self, good_dir: Optional[str] = None, defect_dir: Optional[str] = None) -> MetricsReport:
        """Evaluate PatchCore. Alias for train_and_evaluate."""
        return self.train_and_evaluate()

    def _predictions_to_report(self, predictions: list) -> MetricsReport:
        """Convert anomalib predictions to MetricsReport."""
        y_true = []
        y_scores = []

        for batch in predictions:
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

        return build_metrics_report("patchcore", y_true, y_scores)
