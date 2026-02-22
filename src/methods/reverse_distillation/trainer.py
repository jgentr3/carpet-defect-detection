"""Training pipeline for Reverse Distillation using anomalib."""

import os
from pathlib import Path

import torch
from anomalib.data import Folder
from anomalib.engine import Engine

from src.methods.reverse_distillation.model import RDModel
from src.utils.compat import anomalib_windows_compat


class RDTrainer:
    """Train Reverse Distillation model using anomalib's Engine."""

    def __init__(self, config: dict):
        self.config = config
        self.rd_model = RDModel(config)
        self.model = self.rd_model.get_model()
        self.engine = None
        self.datamodule = None

    def _create_datamodule(self) -> Folder:
        """Create anomalib Folder datamodule from config."""
        data_cfg = self.config.get("data", {})
        rd_cfg = self.config.get("reverse_distillation", {})
        raw_dir = data_cfg.get("raw_dir", "data/raw")
        batch_size = rd_cfg.get("batch_size", 8)

        datamodule = Folder(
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
        return datamodule

    def train(self, max_epochs: int = None) -> str:
        """Train the RD model.

        Args:
            max_epochs: Override epochs from config. Use small values for testing.

        Returns:
            Path to best checkpoint.
        """
        rd_cfg = self.config.get("reverse_distillation", {})
        results_cfg = self.config.get("results", {})
        epochs = max_epochs or rd_cfg.get("epochs", 100)
        models_dir = results_cfg.get("models_dir", "results/models")

        self.datamodule = self._create_datamodule()

        # Detect device
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        devices = 1 if torch.cuda.is_available() else "auto"

        self.engine = Engine(
            default_root_dir=models_dir,
            max_epochs=epochs,
            accelerator=accelerator,
            devices=devices,
            logger=False,
        )

        with anomalib_windows_compat():
            self.engine.fit(model=self.model, datamodule=self.datamodule)

        # Find best checkpoint
        ckpt_dir = Path(models_dir)
        ckpt_files = list(ckpt_dir.rglob("*.ckpt"))
        if ckpt_files:
            best_ckpt = str(sorted(ckpt_files, key=os.path.getmtime)[-1])
        else:
            best_ckpt = None

        return best_ckpt

    def get_engine(self) -> Engine:
        """Return the training engine."""
        return self.engine

    def get_datamodule(self) -> Folder:
        """Return the datamodule (available after train())."""
        return self.datamodule
