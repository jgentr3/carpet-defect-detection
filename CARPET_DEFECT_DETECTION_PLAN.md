# Carpet Defect Detection - Phase 1 POC

## Project Overview
Validate feasibility of deep learning anomaly detection for Shaw Industries carpet inspection. Compare Reverse Distillation (state-of-art for carpet) vs. traditional Gabor filters vs. PatchCore.

## Goals
1. Determine if anomaly detection works on Shaw's tufted carpet products
2. Compare 3 approaches: Reverse Distillation, Gabor Filters, PatchCore
3. Establish baseline performance metrics
4. Create foundation for production deployment if successful

## Prerequisites
- 300-500 images of known-good carpet (single product line)
- 20-50 defect images if available (optional but helpful)
- Python 3.10+
- NVIDIA GPU recommended (can run on CPU for POC)

---

## Phase 1A: Foundation & Data Pipeline (Week 1)

### Objectives
- Set up project structure
- Create data loading and preprocessing pipeline
- Validate image quality and consistency
- Establish evaluation framework

### Deliverables
```
carpet-defect-detection/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── config.yaml                  # Configuration file
├── data/
│   ├── raw/                     # Original images
│   │   ├── good/                # Normal carpet samples
│   │   └── defects/             # Defective samples (if available)
│   ├── processed/               # Preprocessed images
│   └── splits/                  # Train/test splits
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py            # Data loading utilities
│   │   ├── preprocessor.py     # Image preprocessing
│   │   └── augmentation.py     # Data augmentation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── visualization.py    # Plotting utilities
│   │   └── metrics.py          # Evaluation metrics
│   └── analysis/
│       ├── __init__.py
│       └── data_quality.py     # Data quality checks
├── notebooks/
│   └── 01_data_exploration.ipynb
└── tests/
    └── test_data_pipeline.py
```

### Key Features
- **Image validation**: Check resolution, format, lighting consistency
- **Preprocessing pipeline**: Resize, normalize, prepare patches
- **Train/test splits**: 80/20 split with stratification
- **Visualization**: Display sample images, histograms, statistics
- **Data quality report**: Identify issues (lighting variation, blur, artifacts)

### Success Criteria
- All images load without errors
- Consistent preprocessing across dataset
- Data quality report generated
- Ready to begin model development

---

## Phase 1B: Gabor Filter Baseline (Week 2)

### Objectives
- Implement traditional Gabor filter approach
- Establish baseline detection performance
- Fast iteration and parameter tuning

### Deliverables
```
src/
├── methods/
│   ├── __init__.py
│   └── gabor/
│       ├── __init__.py
│       ├── filter_bank.py       # Gabor filter generation
│       ├── optimizer.py         # Parameter optimization
│       └── detector.py          # Defect detection logic
└── experiments/
    └── gabor_baseline.py        # Experiment runner
```

### Key Features
- **Gabor filter bank generation**: Multi-scale, multi-orientation filters
- **Parameter optimization**: Tune frequency, orientation, bandwidth per product
- **Defect detection**: Energy response thresholding
- **Visualization**: Filtered images, energy maps, detected defects
- **Performance metrics**: Precision, recall, F1-score, false positive rate

### Implementation Notes
- Use OpenCV for Gabor filter generation
- Start with 4 orientations (0°, 45°, 90°, 135°)
- 3-4 frequency scales based on carpet texture
- Optimize threshold using good/defect images

### Success Criteria
- Filters generated for carpet texture
- Detection runs on test set
- Baseline metrics established (target: >70% detection)
- Visual inspection shows filter response to defects

---

## Phase 1C: Reverse Distillation Model (Week 3)

### Objectives
- Implement Reverse Distillation (best performer for carpet)
- Train on good carpet images
- Evaluate on test set

### Deliverables
```
src/
├── methods/
│   └── reverse_distillation/
│       ├── __init__.py
│       ├── model.py             # RD architecture
│       ├── trainer.py           # Training loop
│       ├── inference.py         # Inference pipeline
│       └── anomaly_map.py       # Anomaly map generation
└── experiments/
    └── train_rd.py              # Training script
```

### Key Features
- **Model architecture**: 
  - Teacher: Pre-trained WideResNet50 (frozen)
  - Student: Decoder network (trainable)
  - Bottleneck layer for feature compression
- **Training**: Cosine similarity loss between teacher/student features
- **Inference**: Generate pixel-level anomaly maps
- **Evaluation**: AUROC, detection rate, false positive rate

### Implementation Options
**Option A - Use Anomalib** (faster):
```python
from anomalib.models import ReverseDistillation
model = ReverseDistillation(backbone='wide_resnet50_2')
```

**Option B - Implement from scratch** (more control):
- Build encoder-decoder architecture
- Implement reverse distillation loss
- Custom training loop

### Success Criteria
- Model trains successfully on good carpet images
- Anomaly maps generated for test images
- Metrics calculated and logged
- Visual comparison of predictions vs. ground truth

---

## Phase 1D: PatchCore Implementation (Week 3-4)

### Objectives
- Implement PatchCore for comparison
- Build memory bank from good images
- Compare with Reverse Distillation

### Deliverables
```
src/
├── methods/
│   └── patchcore/
│       ├── __init__.py
│       ├── feature_extractor.py # Pre-trained CNN features
│       ├── memory_bank.py       # Coreset construction
│       └── detector.py          # NN-based detection
└── experiments/
    └── run_patchcore.py         # Experiment runner
```

### Key Features
- **Feature extraction**: WideResNet50 or EfficientNet
- **Memory bank**: Coreset subsampling (~10% of features)
- **Detection**: K-nearest neighbor distance
- **Anomaly maps**: Spatial heatmaps

### Implementation Options
**Option A - Use Anomalib**:
```python
from anomalib.models import Patchcore
model = Patchcore(backbone='wide_resnet50_2')
```

**Option B - Minimal implementation**:
- Use timm for feature extraction
- FAISS for fast NN search
- Custom coreset selection

### Success Criteria
- Memory bank built from training data
- Inference runs on test set
- Comparable metrics to Reverse Distillation
- Performance comparison documented

---

## Phase 1E: Evaluation & Reporting (Week 4)

### Objectives
- Compare all three methods
- Generate comprehensive evaluation report
- Provide recommendation for Phase 2

### Deliverables
```
results/
├── metrics/
│   ├── gabor_results.json
│   ├── rd_results.json
│   └── patchcore_results.json
├── visualizations/
│   ├── comparison_plots.png
│   ├── roc_curves.png
│   └── example_detections/
├── reports/
│   └── phase1_evaluation.md
└── models/
    ├── best_rd_model.pth
    └── best_patchcore_bank.pkl
```

### Key Deliverables

**1. Metrics Comparison Table**:
| Method | AUROC | Precision | Recall | F1 | Inference Time | Training Time |
|--------|-------|-----------|--------|----|-----------------|--------------------|
| Gabor | - | - | - | - | - | - |
| RD | - | - | - | - | - | - |
| PatchCore | - | - | - | - | - | - |

**2. Visual Comparison**:
- Side-by-side anomaly maps for sample defects
- ROC curves for all methods
- Example true positives, false positives, false negatives

**3. Recommendations**:
- Which method to pursue for Phase 2
- Resolution requirements for production
- Hardware recommendations
- Estimated ROI

### Success Criteria
- All methods evaluated on same test set
- Clear winner identified (or hybrid approach proposed)
- Documented recommendation with supporting data
- Ready for Phase 2 go/no-go decision

---

## Phase 2: Production Pilot (If Phase 1 Successful)

### Objectives
- Deploy best method from Phase 1 to test production line
- Integrate with line-scan camera
- Build Ignition dashboard for inspector review
- Measure real-world ROI

### High-Level Components
```
carpet-defect-production/
├── deployment/
│   ├── edge_inference/          # GPU inference service
│   ├── camera_integration/      # Line-scan camera driver
│   └── ignition_integration/    # SCADA integration
├── api/
│   └── fastapi_server.py        # REST API for inference
├── ui/
│   └── inspector_review/        # Web interface for QC
└── monitoring/
    ├── performance_tracker.py   # System monitoring
    └── model_drift_detector.py  # Quality drift detection
```

**Note**: Detailed Phase 2 plan will be generated after Phase 1 results.

---

## Phase 3: Scale & Integrate (If Phase 2 Successful)

### Objectives
- Roll out to multiple production lines
- Build per-product model library
- Full Ignition SCADA integration
- MCP server for AI-assisted analysis

**Note**: Detailed Phase 3 plan TBD based on Phases 1-2 learnings.

---

## Getting Started with Claude Code

### Initial Prompt for Claude Code:

```
I need to build a carpet defect detection POC system to validate if deep learning 
anomaly detection works for our tufted carpet manufacturing. 

I want to start with Phase 1A: Foundation & Data Pipeline.

Project structure:
- Load and preprocess carpet images
- Validate image quality and consistency
- Create train/test splits
- Generate data quality report

I have 300-500 images of good carpet in /data/raw/good/ and possibly some defect 
images in /data/raw/defects/. Images are high-resolution JPEGs from production cameras.

Please help me:
1. Set up the project structure
2. Create requirements.txt with necessary dependencies
3. Implement data loading and preprocessing pipeline
4. Build visualization tools for data exploration
5. Generate a data quality report

After this phase is complete, I'll move to Phase 1B (Gabor filters), then 1C 
(Reverse Distillation), then 1D (PatchCore), and finally 1E (evaluation).
```

---

## Configuration File (config.yaml)

```yaml
# Phase 1 POC Configuration

project:
  name: "carpet-defect-detection"
  phase: "1A"
  product_id: "TBD"  # Carpet product being tested

data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  splits_dir: "data/splits"
  image_format: "jpg"
  target_size: [512, 512]  # Patch size for processing
  test_split: 0.2

preprocessing:
  normalize: true
  resize_method: "bilinear"
  padding: "reflect"

gabor:
  orientations: [0, 45, 90, 135]  # degrees
  frequencies: [0.1, 0.2, 0.4]    # cycles per pixel
  sigma: 3.0
  kernel_size: 31

reverse_distillation:
  backbone: "wide_resnet50_2"
  layers: ["layer2", "layer3"]
  input_size: [256, 256]
  batch_size: 8
  epochs: 100
  learning_rate: 0.001

patchcore:
  backbone: "wide_resnet50_2"
  layers: ["layer2", "layer3"]
  coreset_fraction: 0.1
  k_neighbors: 9

evaluation:
  metrics: ["auroc", "precision", "recall", "f1"]
  save_visualizations: true
  num_examples: 10

hardware:
  device: "cuda"  # or "cpu"
  num_workers: 4
```

---

## Requirements.txt Template

```txt
# Core dependencies
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
opencv-python>=4.8.0
pillow>=10.0.0
scikit-learn>=1.3.0
scipy>=1.11.0

# Anomaly detection
anomalib>=1.0.0  # Apache 2.0 - includes RD, PatchCore, FastFlow
timm>=0.9.0      # Pre-trained models

# Fast nearest neighbor (for PatchCore)
faiss-cpu>=1.7.4  # or faiss-gpu if CUDA available

# Visualization & reporting
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.17.0
pandas>=2.0.0

# Configuration
pyyaml>=6.0
omegaconf>=2.3.0

# Utilities
tqdm>=4.65.0
tensorboard>=2.14.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0

# Jupyter (optional)
jupyter>=1.0.0
ipykernel>=6.25.0
```

---

## Key Decision Points

After each phase, evaluate:

**After Phase 1A**: 
- Is data quality sufficient? 
- Do we need more images?
- Are lighting conditions consistent enough?

**After Phase 1B**: 
- Does Gabor baseline detect obvious defects?
- What's the false positive rate?
- Should we proceed with deep learning?

**After Phase 1C**: 
- Does Reverse Distillation outperform Gabor?
- Is training time acceptable?
- What resolution do we need?

**After Phase 1D**: 
- How does PatchCore compare to RD?
- Which method is better for carpet?
- What's the inference speed?

**After Phase 1E**: 
- Go/no-go for Phase 2?
- Which method to productionize?
- What hardware do we need?

---

## Risk Mitigation

**If Phase 1 fails** (detection <70%):
- Carpet texture may be too complex for current methods
- Try higher resolution images
- Try different feature extractors
- Consider supervised learning if defect labels available
- Evaluate commercial systems as alternative

**If Phase 1 succeeds** (detection >85%):
- Proceed to Phase 2 production pilot
- Budget for line-scan camera (~$5K-20K)
- Budget for edge GPU compute (~$2K-10K)
- Plan Ignition integration

---

## Timeline Summary

| Phase | Duration | Milestone |
|-------|----------|-----------|
| 1A | Week 1 | Data pipeline ready |
| 1B | Week 2 | Gabor baseline established |
| 1C | Week 3 | Reverse Distillation trained |
| 1D | Week 3-4 | PatchCore implemented |
| 1E | Week 4 | Evaluation complete, Phase 2 decision |

**Total Phase 1**: 4 weeks part-time effort

---

## Success Metrics

**Minimum viable**:
- 70% detection rate on obvious defects
- <20% false positive rate
- Inference <5 seconds per image (CPU)

**Production-ready**:
- 90% detection rate on all defects
- <5% false positive rate
- Inference <500ms per image (GPU)
- Real-time capable at line speeds

---

## Research Background Summary

### Key Findings from Literature Review

**Carpet-Specific Research** (Forsberg et al., 2024):
- Student-teacher networks (Reverse Distillation) performed best on tufted wool carpet
- 512x512 patch size optimal for carpet texture
- 3D pile structure creates unique challenges vs. flat fabric
- Subtle shade anomalies and thin linear defects are hardest

**Methods Proven on Textiles**:
1. **Reverse Distillation**: 95-100% AUROC on carpet benchmarks
2. **PatchCore**: 95-98% AUROC on MVTec carpet class
3. **Gabor Filters**: 83-98% detection, decades of industrial use

**Commercial Systems**:
- Uster Technologies (EVS Fabriq Vision) - $100K-500K per line
- Use primarily traditional CV (Gabor, Fourier) + some ML
- Proven at production scale but expensive and proprietary

**Resolution Requirements**:
- 8K-16K line-scan cameras for production (tuft-level detection)
- Phase 1 POC can use lower resolution to validate approach
- Full production needs 0.01-0.02" per pixel

---

## Next Steps

1. **Create GitHub repository** with this plan as README
2. **Open repo in Claude Code** and start with Phase 1A prompt
3. **Collect carpet images** (300-500 good samples minimum)
4. **Work through phases sequentially** with Claude Code
5. **Document results** at each phase gate
6. **Make Phase 2 decision** based on Phase 1 results

---

## Support Resources

**Documentation**:
- Anomalib: https://anomalib.readthedocs.io/
- Reverse Distillation Paper: https://arxiv.org/abs/2106.08265
- Carpet Detection Paper: https://arxiv.org/abs/2407.18450
- Gabor Filter Tutorial: OpenCV documentation

**Key Papers**:
- "Textile Anomaly Detection: Evaluation of the State-of-the-Art for Automated Quality Inspection of Carpet" (Forsberg et al., 2024)
- "Anomaly Detection via Reverse Distillation from One-Class Embedding" (Deng et al., 2022)
- "Towards Total Recall in Industrial Anomaly Detection" (Roth et al., 2022) - PatchCore

---

## License & Legal

All recommended libraries use permissive licenses:
- **Anomalib**: Apache 2.0 ✓
- **PyTorch**: BSD ✓
- **OpenCV**: Apache 2.0 ✓
- **timm**: Apache 2.0 ✓

Safe for commercial use at Shaw Industries without disclosure requirements.

---

## Contact & Escalation

**Phase gates require approval**:
- After Phase 1A: Data quality check
- After Phase 1B: Baseline performance review
- After Phase 1E: Go/no-go for Phase 2

**Success requires**:
- Minimum 300 good carpet images
- Consistent lighting and camera setup
- At least a few defect examples for validation
- GPU access for training (Phase 1C-D)

---

*This plan is designed for iterative development with Claude Code. Each phase is self-contained and produces concrete deliverables. Adjust timeline and scope based on results at each gate.*
