"""PatchCore model wrapper using anomalib."""

from anomalib.models import Patchcore

from src.utils.compat import local_backbone_weights


class PatchCoreModel:
    """Wrapper around anomalib's Patchcore model."""

    def __init__(self, config: dict):
        self.config = config
        pc_cfg = config.get("patchcore", {})
        self.backbone = pc_cfg.get("backbone", "wide_resnet50_2")
        self.layers = pc_cfg.get("layers", ["layer2", "layer3"])
        self.coreset_sampling_ratio = pc_cfg.get("coreset_sampling_ratio", 0.1)
        self.num_neighbors = pc_cfg.get("num_neighbors", 9)

        with local_backbone_weights(config):
            self.model = Patchcore(
                backbone=self.backbone,
                layers=self.layers,
                coreset_sampling_ratio=self.coreset_sampling_ratio,
                num_neighbors=self.num_neighbors,
            )

    def get_model(self) -> Patchcore:
        """Return the underlying anomalib model."""
        return self.model
