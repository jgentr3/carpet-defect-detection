"""Memory bank utilities for PatchCore."""

import os
import pickle
from pathlib import Path
from typing import Optional

import torch


def save_memory_bank(model, path: str):
    """Save PatchCore memory bank to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # The memory bank is stored in the model's torch_model
    torch_model = model.model if hasattr(model, 'model') else model
    state = {
        'memory_bank': torch_model.memory_bank if hasattr(torch_model, 'memory_bank') else None,
    }
    with open(path, 'wb') as f:
        pickle.dump(state, f)


def get_memory_bank_stats(model) -> dict:
    """Get statistics about the PatchCore memory bank."""
    torch_model = model.model if hasattr(model, 'model') else model
    stats = {"has_memory_bank": False}

    if hasattr(torch_model, 'memory_bank') and torch_model.memory_bank is not None:
        mb = torch_model.memory_bank
        if isinstance(mb, torch.Tensor):
            stats.update({
                "has_memory_bank": True,
                "shape": list(mb.shape),
                "num_patches": mb.shape[0],
                "feature_dim": mb.shape[1] if mb.ndim > 1 else 0,
                "dtype": str(mb.dtype),
            })
    return stats
