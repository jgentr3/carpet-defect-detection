"""Cross-platform compatibility utilities."""

import sys
import functools
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch as mock_patch

import torch


def register_anomalib_safe_globals():
    """Register anomalib types as safe globals for torch.load(weights_only=True)."""
    try:
        from anomalib.models.image.reverse_distillation.anomaly_map import AnomalyMapGenerationMode
        torch.serialization.add_safe_globals([AnomalyMapGenerationMode])
    except (ImportError, AttributeError):
        pass


def _make_patched_create_model(weights_path: str):
    """Build a patched timm.create_model that loads backbone weights from a local file.

    When anomalib creates a backbone via timm.create_model('wide_resnet50_2', pretrained=True, ...),
    this patch intercepts the call and injects pretrained_cfg_overlay={'file': weights_path}
    so timm loads from disk instead of downloading.
    """
    import timm

    _original_create_model = timm.create_model.__wrapped__ if hasattr(timm.create_model, '__wrapped__') else timm.create_model

    @functools.wraps(_original_create_model)
    def patched_create_model(model_name, pretrained=False, **kwargs):
        if pretrained and "pretrained_cfg_overlay" not in kwargs:
            kwargs["pretrained_cfg_overlay"] = {"file": weights_path}
        return _original_create_model(model_name, pretrained=pretrained, **kwargs)

    return patched_create_model


@contextmanager
def local_backbone_weights(config: dict):
    """Context manager that patches timm to load backbone weights from a local file.

    Reads ``config['backbone']['weights_path']``. If set, all timm.create_model
    calls within the context will load pretrained weights from that file instead
    of downloading. If not set (null/empty), this is a no-op.

    Usage::

        with local_backbone_weights(config):
            model = ReverseDistillation(backbone="wide_resnet50_2")
    """
    weights_path = (config.get("backbone") or {}).get("weights_path")
    if weights_path:
        weights_path = str(Path(weights_path).resolve())
        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"Backbone weights not found: {weights_path}\n"
                f"Download wide_resnet50_2 weights and set backbone.weights_path in config.yaml"
            )
        patched = _make_patched_create_model(weights_path)
        with mock_patch("timm.create_model", patched):
            yield
    else:
        yield


def _patched_create_versioned_dir(root_dir: Path) -> Path:
    """Windows-compatible version of anomalib's create_versioned_dir.

    Avoids symlink creation which requires elevated privileges on Windows.
    """
    root_dir = Path(root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    existing_versions = sorted(
        [d for d in root_dir.iterdir() if d.is_dir() and d.name.startswith("v")],
        key=lambda d: int(d.name[1:]) if d.name[1:].isdigit() else -1,
    )

    if existing_versions:
        latest_version = int(existing_versions[-1].name[1:])
        new_version = latest_version + 1
    else:
        new_version = 0

    new_version_dir = root_dir / f"v{new_version}"
    new_version_dir.mkdir(parents=True, exist_ok=True)

    if sys.platform != "win32":
        latest_link_path = root_dir / "latest"
        if latest_link_path.is_symlink() or latest_link_path.exists():
            latest_link_path.unlink()
        latest_link_path.symlink_to(new_version_dir, target_is_directory=True)

    return new_version_dir


@contextmanager
def anomalib_windows_compat():
    """Context manager that patches anomalib's symlink usage on Windows."""
    if sys.platform == "win32":
        with mock_patch("anomalib.utils.path.create_versioned_dir", _patched_create_versioned_dir), \
             mock_patch("anomalib.engine.engine.create_versioned_dir", _patched_create_versioned_dir):
            yield
    else:
        yield
