# Bangladeshi Banknote Analysis & Authentication Framework — Comprehensive User Guide

Welcome to the comprehensive user guide for the **Bangladeshi Banknote Analysis & Authentication Framework**. This deep-learning framework provides end-to-end processing, computer vision preprocessing, classification, authenticity analysis, quality assessment, explainable AI (Grad-CAM), model evaluation, and an interactive Streamlit web dashboard.

---

## Table of Contents

1. [Introduction & Overview](#1-introduction--overview)
2. [Supported Modules & Datasets](#2-supported-modules--datasets)
3. [Environment Setup & Installation](#3-environment-setup--installation)
4. [System Architecture & Data Flow](#4-system-architecture--data-flow)
5. [Dataset Preparation & Image Preprocessing](#5-dataset-preparation--image-preprocessing)
6. [Configuration Management](#6-configuration-management)
7. [Model Training & Resuming](#7-model-training--resuming)
8. [Model Evaluation & Benchmarking](#8-model-evaluation--benchmarking)
9. [Inference & Prediction Pipeline](#9-inference--prediction-pipeline)
10. [Explainable AI (Grad-CAM Visualizations)](#10-explainable-ai-grad-cam-visualizations)
11. [Interactive Web Dashboard (Streamlit)](#11-interactive-web-dashboard-streamlit)
12. [Testing & Quality Assurance](#12-testing--quality-assurance)
13. [Directory Structure Reference](#13-directory-structure-reference)

---

## 1. Introduction & Overview

The **Banknote Authentication System** is a modular PyTorch-based vision pipeline tailored for automated analysis of Bangladeshi paper currency.

### Key Features
* **Multi-Task Vision Capabilities**:
  * **Denomination Recognition**: Identifies 9 Bangladeshi Taka bill values (2, 5, 10, 20, 50, 100, 200, 500, 1000 Taka).
  * **Authenticity Anomaly Detection**: Classifies currency notes as **Genuine** vs. **Counterfeit**.
  * **Quality & Damage Assessment**: Categorizes banknote physical condition (**Good** vs. **Damaged**).
  * **Image Segmentation & Alignment**: Preprocesses raw image captures with adaptive edge/contour detection and perspective transformation.
* **Diverse Model Zoo**: Supports Custom CNN, ResNet-50, EfficientNet (B0/B3), MobileNet-V3, Vision Transformer (ViT), and Swin Transformer.
* **Explainability (Grad-CAM)**: Visualizes feature heatmaps to reveal exact visual cues (watermarks, security threads, micro-printings) driving model decisions.
* **Interactive Streamlit Dashboard**: Provides web-based real-time image uploads, metric visualizations, probability distributions, and Grad-CAM overlays.
* **Production-Grade Infrastructure**: Full type annotations (Pylance Standard), immutable dataclasses, decoupled trainer/checkpoint architecture, and automated test suite.

---

## 2. Supported Modules & Datasets

| Module | Tasks | Target Classes | Recommended Datasets |
| :--- | :--- | :--- | :--- |
| **Denomination** | Banknote value classification | `2`, `5`, `10`, `20`, `50`, `100`, `200`, `500`, `1000` | [Bangladeshi Banknote Dataset](https://www.kaggle.com/datasets/rahnumatasnim1604103/bangladeshi-banknote-dataset/data) |
| **Authenticity** | Genuine vs. Counterfeit detection | `Genuine`, `Counterfeit` | [Bangladeshi Counterfeit Currency Image Dataset](https://data.mendeley.com/datasets/gzzz5nrvbn/1) & [JaalTaka](https://data.mendeley.com/datasets/2m7wk5cy4c/2) |
| **Quality** | Physical condition assessment | `Good`, `Damaged` | Custom quality / damaged currency dataset |
| **Segmentation** | Contour extraction & perspective warp | Transformed single banknote ROI | Any raw photo containing a banknote on flat background |

> [!NOTE]
> Dataset images should be placed in `data/raw/<module_name>/` or indexed via metadata CSV files in `reports/`.

---

## 3. Environment Setup & Installation

### Prerequisites
* **Python**: `>= 3.12`
* **GPU (Optional but recommended)**: NVIDIA GPU with CUDA support for accelerated PyTorch training.
* **Docker / Dev Container (Optional)**: VS Code DevContainer ready.

### Local Installation Steps

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Deadman621/banknote-authentication.git
   cd banknote-authentication
   ```

2. **Set Up Python Virtual Environment**:
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate  # On Linux/macOS
   # venv\Scripts\activate   # On Windows
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Workspace Package in Editable Mode**:
   ```bash
   pip install -e .
   ```

### Docker & Dev Container Setup

For reproducible isolated environments:
* Open the repository in **VS Code**.
* When prompted, click **"Reopen in Container"** (uses [.devcontainer/devcontainer.json](file:///workspace/.devcontainer/devcontainer.json) and [docker/Dockerfile](file:///workspace/docker/Dockerfile)).

---

## 4. System Architecture & Data Flow

The project follows a 3-layer modular architecture:

```mermaid
flowchart TD
    A[Raw Banknote Images] --> B[Layer 1: Preprocessing & Augmentation]
    B --> C[PyTorch DataLoader]
    C --> D[Layer 2: Model Registry]
    D --> E[Custom CNN / ResNet50 / EfficientNet / MobileNetV3 / ViT]
    E --> F[Layer 3: Shared Pipeline]
    F --> G[Training Engine & Callbacks]
    F --> H[Evaluation & Benchmark Metrics]
    F --> I[Grad-CAM Explainability]
    F --> J[Inference & Streamlit Web Dashboard]
```

### Module Design Philosophy
1. **Immutable Configuration**: YAML files parsed into frozen, typed dataclasses.
2. **Decoupled Callbacks**: Checkpoint creation, metric calculation, and logging are managed outside the main trainer engine loop.
3. **Thin Execution Layer**: CLI scripts in `scripts/` serve as lightweight orchestrators for application classes in `src/application/`.

---

## 5. Dataset Preparation & Image Preprocessing

### Preprocessing Single Images
To clean, detect contours, adjust orientation, and crop a single banknote image:

```bash
python scripts/preprocess_image.py --input data/raw/sample.jpg --output data/processed/sample_aligned.png
```

### Batch Dataset Preprocessing
To recursively process an entire raw dataset folder into an aligned output folder:

```bash
python scripts/preprocess.py --input data/raw/denomination --output data/processed/denomination
```

> [!TIP]
> Preprocessing settings (e.g., Canny edge thresholds, target aligned dimensions `1200x500`, Gaussian kernel size) can be configured in [configs/common.yaml](file:///workspace/configs/common.yaml).

---

## 6. Configuration Management

Configuration parameters are hierarchically structured:

```text
configs/
├── common.yaml          # Global defaults (seed, batch size, preprocessing, device)
├── trainer.yaml         # Optimizer, scheduler, loss, epochs, AMP settings
├── augmentation.yaml    # Albumentations transforms & augmentation parameters
├── inference.yaml       # Device resolution, batch inference config
├── models/              # Model specific configs
│   ├── cnn.yaml
│   ├── resnet50.yaml
│   ├── efficientnet_b0.yaml
│   ├── mobilenet_v3.yaml
│   ├── vit.yaml
│   └── swin_transformer.yaml
└── modules/             # Task specific configs
    ├── denomination.yaml
    ├── authenticity.yaml
    ├── quality.yaml
    └── segmentation.yaml
```

### Example Model Config ([configs/models/resnet50.yaml](file:///workspace/configs/models/resnet50.yaml)):
```yaml
model:
  name: resnet50
  pretrained: true
  freeze_features: false
```

### Example Task Config ([configs/modules/denomination.yaml](file:///workspace/configs/modules/denomination.yaml)):
```yaml
module:
  name: denomination
dataset:
  root: data/raw/denomination/Bangladeshi_Paper_Currency_Raw
  image_size: 224
  num_classes: 9
  class_names: [2, 5, 10, 20, 50, 100, 200, 500, 1000]
```

---

## 7. Model Training & Resuming

Use [scripts/train.py](file:///workspace/scripts/train.py) to train models across tasks and model architectures.

### Command Syntax

```bash
python scripts/train.py \
  --module <module_name> \
  --model <model_name> \
  [--experiment-name <custom_name>] \
  [--train-split 0.8]
```

### Common Command Examples

1. **Train Denomination Classifier with ResNet-50**:
   ```bash
   python scripts/train.py --module denomination --model resnet50 --experiment-name denom_resnet50_run1
   ```

2. **Train Authenticity Anomaly Detector with EfficientNet-B0**:
   ```bash
   python scripts/train.py --module authenticity --model efficientnet_b0 --experiment-name auth_effnet_v1
   ```

3. **Train Quality Model with Vision Transformer (ViT)**:
   ```bash
   python scripts/train.py --module quality --model vit --experiment-name quality_vit_run
   ```

4. **Resume Training from Existing Experiment Directory**:
   ```bash
   python scripts/train.py --resume experiments/denom_resnet50_run1
   ```

5. **Initialize New Experiment from Checkpoint**:
   ```bash
   python scripts/train.py --module denomination --model resnet50 --checkpoint experiments/denom_resnet50_run1/checkpoints/best.pt
   ```

### Experiment Output Directory Hierarchy
Every training run generates a self-contained output directory under `experiments/<experiment_name>/`:
```text
experiments/denom_resnet50_run1/
├── config.yaml          # Merged immutable configuration snapshot
├── checkpoints/
│   ├── best.pt          # Top validation loss/metric checkpoint
│   └── last.pt          # Latest epoch checkpoint
├── logs/                # TensorBoard & console log history
└── evaluation/          # Metrics JSON & confusion matrix outputs
```

---

## 8. Model Evaluation & Benchmarking

### Evaluating a Single Experiment Checkpoint
To run formal evaluation on test splits and generate metrics & confusion matrices:

```bash
python scripts/evaluate.py --experiment-root experiments/denom_resnet50_run1 --checkpoint-name best.pt
```

Outputs will be saved in `experiments/denom_resnet50_run1/evaluation/`:
* `metrics.json` (Loss, Accuracy, Precision, Recall, F1 Score, ROC-AUC)
* `confusion_matrix.json` / `confusion_matrix.png`

### Comparing Multiple Trained Models
To compare performance across multiple model runs and output a benchmark CSV report:

```bash
python scripts/compare_models.py \
  --experiment-roots experiments/denom_cnn experiments/denom_resnet50 experiments/denom_vit \
  --checkpoint-name best.pt \
  --output reports/model_comparison.csv
```

---

## 9. Inference & Prediction Pipeline

### CLI Inference (Single Image or Folder)

Use [scripts/predict.py](file:///workspace/scripts/predict.py) for standalone predictions:

```bash
# Single image prediction
python scripts/predict.py --experiment-root experiments/denom_resnet50_run1 --image data/test_note.jpg

# Batch folder prediction
python scripts/predict.py --experiment-root experiments/denom_resnet50_run1 --image data/test_samples/
```

**Sample Console Output**:
```text
Image: test_note.jpg
Prediction: 500
Confidence: 0.9984
----------------------------------------
```

### Programmatic Python Inference API

Inference can be integrated directly into third-party Python applications:

```python
from pathlib import Path
from src.application.experiment import ExperimentApplication
from src.application.inference import InferenceApplication

# 1. Load experiment context and model
experiment_app = ExperimentApplication()
inference_app = InferenceApplication()

context = experiment_app.prepare(existing_run=Path("experiments/denom_resnet50_run1"))
model = inference_app.prepare_model(
    context=context,
    checkpoint=context.paths.checkpoints / "best.pt",
)

# 2. Perform prediction on image file
result = inference_app.predict_with_module(
    context=context,
    model=model,
    image=Path("data/test_note.jpg"),
)

# 3. Inspect prediction details
print(f"Class Index: {result.predicted_class}")
print(f"Confidence: {result.confidence:.4f}")
print(f"Probabilities: {result.probabilities}")
```

---

## 10. Explainable AI (Grad-CAM Visualizations)

Grad-CAM (Gradient-weighted Class Activation Mapping) produces visual heatmaps highlighting pixel regions that influenced model decision-making (e.g., printed numerals, security thread, watermark region).

### Generating Grad-CAM Overlays via CLI

```bash
python scripts/generate_gradcam.py \
  --experiment-root experiments/denom_resnet50_run1 \
  --image data/test_note.jpg \
  --output reports/gradcam_overlay.png
```

> [!TIP]
> You can target specific internal feature layers using `--target-layer layer4` or target specific class indices with `--target-class 7`.

---

## 11. Interactive Web Dashboard (Streamlit)

The framework includes a browser-based dashboard for interactive testing, real-time prediction, and visual Grad-CAM exploration.

### Launching the Dashboard

Run via helper script:
```bash
python scripts/dashboard.py
```

Or run Streamlit directly:
```bash
streamlit run src/dashboard/app.py
```

### Dashboard Workflows & Controls

1. **Sidebar Options**:
   * **Experiment root**: Path to trained experiment (e.g., `experiments/denom_resnet50_run1`).
   * **Checkpoint**: Checkpoint filename (default `best.pt`).
   * **Grad-CAM target layer**: Optional specific layer name.
   * **Show Grad-CAM**: Toggle heatmap generation.
2. **Main Canvas**:
   * **Upload Banknote Image**: Supports JPG, PNG, WEBP, BMP.
   * **Click "Analyze"**: Displays predicted class label, confidence gauge, class probability breakdown JSON, and visual Grad-CAM heatmap overlay.

---

## 12. Testing & Quality Assurance

The framework maintains extensive unit and integration test coverage.

### Running Test Suites

Execute all unit and integration tests with `pytest`:

```bash
# Run entire test suite
pytest

# Run tests with detailed missing coverage report
pytest --cov=src --cov-report=term-missing

# Run specific test modules
pytest tests/test_end_to_end.py
pytest tests/test_dashboard.py
pytest tests/inference/test_predictor.py
```

### Code Formatting & Type Checks

```bash
# Check code style with ruff
ruff check src/ scripts/ tests/

# Type check with mypy
mypy src/
```

---

## 13. Directory Structure Reference

```text
banknote-authentication/
├── configs/                   # YAML configuration files
│   ├── common.yaml
│   ├── trainer.yaml
│   ├── augmentation.yaml
│   ├── inference.yaml
│   ├── models/                # CNN, ResNet50, EfficientNet, MobileNetV3, ViT
│   └── modules/               # Denomination, Authenticity, Quality, Segmentation
├── data/                      # Raw and processed banknote image storage
├── docs/                      # Architectural & phase context documentation
│   ├── architecture.md
│   └── post_phase_8_context.md
├── experiments/               # Output training runs, checkpoints & logs
├── reports/                   # Benchmarks, CSVs, metadata & Grad-CAM outputs
├── scripts/                   # CLI entry points
│   ├── preprocess.py          # Batch dataset preprocessing
│   ├── preprocess_image.py    # Single image preprocessing
│   ├── train.py               # Model training launcher
│   ├── evaluate.py            # Evaluation & metric generation
│   ├── predict.py             # CLI inference script
│   ├── generate_gradcam.py    # Grad-CAM heatmap generator
│   ├── compare_models.py      # Benchmark comparison tool
│   └── dashboard.py           # Streamlit app launcher
├── src/                       # Core python library source code
│   ├── application/           # High-level orchestrators
│   ├── augmentation/          # Albumentations transforms
│   ├── checkpoint/            # Checkpointing utilities
│   ├── core/                  # Configuration parsing & context
│   ├── dashboard/             # Streamlit app implementation
│   ├── datasets/              # PyTorch Dataset loaders
│   ├── evaluation/            # Metrics & confusion matrix calculation
│   ├── explainability/        # Grad-CAM hook management & visualization
│   ├── inference/             # Inference state & predictor
│   ├── models/                # PyTorch neural network architectures
│   ├── modules/               # Domain modules & registry
│   ├── preprocessing/         # Image alignment & contour detection
│   ├── training/              # Shared training engine
│   └── utils/                 # Image & logging helper functions
├── tests/                     # Automated pytest test suites
├── pyproject.toml             # Build system & tool configurations
└── requirements.txt           # Python dependency requirements
```

---
*Generated for the Bangladeshi Banknote Authentication Project. For inquiries or updates, refer to repository issue trackers or maintainers.*
