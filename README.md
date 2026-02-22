# Carpet Defect Detection POC

Deep learning anomaly detection for tufted carpet inspection. Compares three methods — all trained only on known-good images (unsupervised anomaly detection):

| Method | Approach | Training |
|--------|----------|----------|
| **Gabor Filters** | Traditional filter bank + energy thresholding | No training needed |
| **Reverse Distillation** | Teacher-student feature reconstruction | Gradient-based (100 epochs) |
| **PatchCore** | Memory bank of normal patch features | Single forward pass |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run everything: synthetic data → all methods → comparison report
python experiments/quick_start.py --synthetic --epochs 5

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

## Configuration

All parameters are in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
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

## Success Metrics

- **Minimum viable**: 70% detection rate, <20% false positive rate
- **Production-ready**: 90% detection rate, <5% false positive rate
- Primary metric: **AUROC**
