"""Reverse Distillation model wrapper using anomalib."""

from anomalib.models import ReverseDistillation

from src.utils.compat import local_backbone_weights


class RDModel:
    """Wrapper around anomalib's ReverseDistillation model."""

    def __init__(self, config: dict):
        self.config = config
        rd_cfg = config.get("reverse_distillation", {})
        self.backbone = rd_cfg.get("backbone", "wide_resnet50_2")
        self.layers = rd_cfg.get("layers", ["layer1", "layer2", "layer3"])

        with local_backbone_weights(config):
            self.model = ReverseDistillation(
                backbone=self.backbone,
                layers=self.layers,
            )

    def get_model(self) -> ReverseDistillation:
        """Return the underlying anomalib model."""
        return self.model
