# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

POC to validate deep learning anomaly detection for Shaw Industries tufted carpet inspection. Compares three methods: **Reverse Distillation** (state-of-art for carpet), **Gabor Filters** (traditional baseline), and **PatchCore** (memory-bank approach). All three are trained only on known-good carpet images (unsupervised anomaly detection).

## Development Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/

# Run a single test file
pytest tests/test_data_pipeline.py -v

# Run with coverage
pytest --cov=src tests/
```

## Project Architecture

The codebase is organized around three detection methods and a shared data/evaluation pipeline:

```
src/
├── data/           # Shared data loading, preprocessing, augmentation
├── utils/          # Shared visualization and metrics utilities
├── analysis/       # Data quality checks
└── methods/
    ├── gabor/      # Phase 1B: Traditional filter-based detection
    ├── reverse_distillation/  # Phase 1C: Teacher-student deep learning
    └── patchcore/  # Phase 1D: Memory-bank nearest-neighbor detection
experiments/        # Standalone scripts to run each method
results/            # Output metrics (JSON), visualizations, saved models
notebooks/          # Jupyter notebooks for exploration
data/
├── raw/good/       # 300-500 known-good carpet images (JPEG, high-res)
├── raw/defects/    # 20-50 defect images if available
├── processed/      # Preprocessed images (512x512 patches)
└── splits/         # Train/test split files (80/20)
```

## Configuration

All methods are configured via `config.yaml`. Key parameters:

- **Target patch size**: 512×512 pixels (optimal for carpet texture per Forsberg et al.)
- **Backbone**: WideResNet50 (`wide_resnet50_2`) for both RD and PatchCore, extracting features from `layer2` and `layer3`
- **Gabor orientations**: 0°, 45°, 90°, 135° at frequencies [0.1, 0.2, 0.4] cycles/pixel
- **PatchCore coreset**: 10% subsampling, k=9 neighbors
- **RD training**: 100 epochs, lr=0.001, batch=8, cosine similarity loss
- **Hardware**: defaults to `cuda`, falls back to `cpu`
- **Backbone weights**: Set `backbone.weights_path` in `config.yaml` to load from a local file (for offline/air-gapped use). When `null`, weights download from HuggingFace. Export with `python experiments/export_backbone_weights.py`

## Method Architecture Details

**Gabor Baseline** (`src/methods/gabor/`): OpenCV Gabor filter bank → energy response maps → threshold-based detection. Fast, interpretable, no training required.

**Reverse Distillation** (`src/methods/reverse_distillation/`): Frozen WideResNet50 teacher + trainable decoder student. Student learns to reconstruct normal features only; anomalies produce high cosine similarity loss. Can use `anomalib.models.ReverseDistillation` or custom implementation.

**PatchCore** (`src/methods/patchcore/`): Extract patch features via WideResNet50, subsample into a coreset memory bank using greedy approximation, then detect anomalies via k-NN distance at inference. Can use `anomalib.models.Patchcore` or FAISS-backed custom implementation.

## Phased Development Plan

| Phase | Goal | Key Deliverable |
|-------|------|-----------------|
| 1A | Data pipeline | Preprocessing, train/test splits, quality report |
| 1B | Gabor baseline | >70% detection, metrics established |
| 1C | Reverse Distillation | Trained model, anomaly maps, AUROC |
| 1D | PatchCore | Memory bank, comparison metrics |
| 1E | Evaluation | Side-by-side comparison, Phase 2 go/no-go |

Work phases sequentially. Each phase produces concrete deliverables before moving to the next.

## Success Metrics

- **Minimum viable**: 70% detection rate, <20% false positive rate, <5s inference/image (CPU)
- **Production-ready**: 90% detection rate, <5% false positive rate, <500ms/image (GPU)
- Primary metric is **AUROC**; also track precision, recall, F1.

## Key Implementation Notes

- Use `anomalib` (Apache 2.0) as first-choice implementation for RD and PatchCore to reduce boilerplate
- Use `faiss-cpu` for PatchCore k-NN if implementing without anomalib
- All results (metrics JSON, ROC curves, anomaly map visualizations) save to `results/`
- Save best models to `results/models/` (`.pth` for RD, `.pkl` for PatchCore memory bank)
- The `config.yaml` `phase` field should reflect the current active phase (e.g., `"1A"`)

## Dependencies (requirements.txt template)

```
torch>=2.0.0, torchvision>=0.15.0, numpy>=1.24.0
opencv-python>=4.8.0, pillow>=10.0.0
scikit-learn>=1.3.0, scipy>=1.11.0
anomalib>=1.0.0, timm>=0.9.0, faiss-cpu>=1.7.4
matplotlib>=3.7.0, seaborn>=0.12.0, plotly>=5.17.0, pandas>=2.0.0
pyyaml>=6.0, omegaconf>=2.3.0
tqdm>=4.65.0, tensorboard>=2.14.0
pytest>=7.4.0, pytest-cov>=4.1.0
```
