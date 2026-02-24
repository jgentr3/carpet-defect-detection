# Carpet Defect Detection POC

Deep learning anomaly detection for tufted carpet inspection. Compares three methods — all trained only on known-good images (unsupervised anomaly detection):

| Method | Approach | Training |
|--------|----------|----------|
| **Gabor Filters** | Traditional filter bank + energy thresholding | No training needed |
| **Reverse Distillation** | Teacher-student feature reconstruction | Gradient-based (100 epochs) |
| **PatchCore** | Memory bank of normal patch features | Single forward pass |

## Prerequisites

- **Python 3.10 - 3.13** (3.14+ may have dependency compatibility issues with `faiss-cpu` or `anomalib`)
- **GPU optional** — all methods work on CPU (RD training is ~15s/epoch on CPU)
- All commands must be run **from the repository root** (`config.yaml` uses relative paths)

## Quick Start

```bash
git clone <repo-url>
cd carpet-defect-detection

# Install dependencies
pip install -r requirements.txt

# Verify installation (fast, ~20s, no GPU or data needed)
pytest tests/ -v -m "not slow"

# Run everything: synthetic data → all methods → comparison report (~3 min on CPU)
python experiments/quick_start.py --synthetic --epochs 2

# View the report
cat results/reports/phase1_evaluation.md
```

## Using Real Data

1. Place normal carpet images in `data/raw/good/` (minimum 30 images)
2. Place defective images in `data/raw/defects/` (minimum 8 images)
3. Run data preparation:
   ```bash
   python experiments/prepare_data.py --config config.yaml
   ```
4. Run all methods:
   ```bash
   python experiments/quick_start.py --epochs 100
   ```

## Running Individual Methods

```bash
# Gabor baseline
python experiments/gabor_baseline.py --config config.yaml

# Reverse Distillation (5 epochs for quick test, 100 for full training)
python experiments/train_rd.py --config config.yaml --epochs 5

# PatchCore
python experiments/run_patchcore.py --config config.yaml

# Compare all results
python experiments/compare_all.py --config config.yaml
```

## Offline / Air-Gapped Setup

The RD and PatchCore methods use a WideResNet50 backbone (~276 MB) that is normally downloaded from HuggingFace on first run. For machines without internet access:

**1. Export weights** (on a machine with internet):
```bash
python experiments/export_backbone_weights.py --output weights/wide_resnet50_2.pth
```

**2. Copy** the `weights/` directory to the target machine.

**3. Set the path** in `config.yaml`:
```yaml
backbone:
  weights_path: "weights/wide_resnet50_2.pth"
```

When `weights_path` is set, no internet access is needed. When it is `null` (the default), weights are downloaded automatically.

## Configuration

All parameters are in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `backbone.weights_path` | null | Path to local backbone weights (null = download) |
| `data.patch_size` | 512 | Image size for Gabor processing |
| `data.image_size` | 256 | Image size for anomalib methods |
| `gabor.orientations` | [0, 45, 90, 135] | Filter orientations in degrees |
| `gabor.frequencies` | [0.1, 0.2, 0.4] | Filter frequencies (cycles/pixel) |
| `reverse_distillation.backbone` | wide_resnet50_2 | Feature extractor backbone |
| `reverse_distillation.epochs` | 100 | Training epochs |
| `patchcore.coreset_sampling_ratio` | 0.1 | Memory bank subsampling ratio |
| `patchcore.num_neighbors` | 9 | k-NN neighbors for scoring |
| `hardware.device` | auto | `auto`, `cuda`, or `cpu` |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest --cov=src tests/

# Skip slow integration tests (RD + PatchCore training)
pytest tests/ -v -m "not slow"
```

## Project Structure

```
src/
├── data/           # Data loading, preprocessing, augmentation, synthetic generation
├── utils/          # Metrics, visualization, comparison, report generation
├── analysis/       # Data quality checks
└── methods/
    ├── gabor/      # Gabor filter bank + threshold-based detection
    ├── reverse_distillation/  # anomalib RD wrapper
    └── patchcore/  # anomalib PatchCore wrapper
experiments/        # CLI scripts for each method + comparison
results/            # Metrics JSON, visualizations, reports, model checkpoints
tests/              # Unit and integration tests
notebooks/          # Jupyter notebooks for exploration
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `pip install` fails for `faiss-cpu` | Use Python 3.10-3.13, or remove `faiss-cpu` from requirements.txt (only needed for custom PatchCore, not the anomalib version) |
| `pip install` fails for `anomalib` | Ensure `torch` is installed first: `pip install torch torchvision && pip install -r requirements.txt` |
| `FileNotFoundError: config.yaml` | Run all commands from the repository root directory |
| `OSError: [WinError 1314]` symlink error | Already handled — the codebase patches anomalib's symlink usage on Windows |
| RD training is slow | Use `--epochs 2` for smoke testing; full training (100 epochs) benefits from a GPU |

## Success Metrics

- **Minimum viable**: 70% detection rate, <20% false positive rate
- **Production-ready**: 90% detection rate, <5% false positive rate
- Primary metric: **AUROC**
