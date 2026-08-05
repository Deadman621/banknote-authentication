# Bangladeshi Banknote Analysis & Authentication Framework

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end modular deep-learning framework for automated analysis, pre-processing, denomination recognition, authenticity verification, quality assessment, and explainable AI (Grad-CAM) for Bangladeshi paper currency.

> **Full Documentation**: For detailed workflows, CLI options, programmatic APIs, and configuration guides, check out the [Comprehensive User Guide](USER_GUIDE.md).

---

## Key Features

* **Multi-Task Vision Capabilities**:
  * **Denomination Recognition**: 9 Bangladeshi banknote values (2, 5, 10, 20, 50, 100, 200, 500, 1000 Taka).
  * **Authenticity Detection**: Binary classification for **Genuine** vs. **Counterfeit** notes.
  * **Quality & Damage Assessment**: **Good** vs. **Damaged** condition evaluation.
  * **Segmentation & Alignment**: Adaptive Canny edge detection, contour extraction, and perspective transformation.
* **Model Zoo**: Supports Custom CNN, ResNet-50, EfficientNet (B0/B3), MobileNet-V3, Vision Transformer (ViT), and Swin Transformer.
* **Explainability (Grad-CAM)**: Heatmap visualization of decision features (watermarks, security threads, micro-printings).
* **Interactive Streamlit Dashboard**: Web application for interactive prediction and visual inspection.
* **Production Architecture**: Type hints (Pylance Standard), immutable configuration management, decoupled callbacks, and full unit test coverage.

---

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/Deadman621/banknote-authentication.git
cd banknote-authentication

# Create virtual environment & activate
python3.12 -m venv venv
source venv/bin/activate

# Install requirements & editable package
pip install -r requirements.txt
pip install -e .
```

### 2. Preprocess Images

```bash
python scripts/preprocess_image.py --input data/raw/sample.jpg --output data/processed/sample.png
```

### 3. Train a Model

```bash
# Train Denomination Classifier using ResNet-50
python scripts/train.py --module denomination --model resnet50 --experiment-name denom_resnet50
```

### 4. Evaluate & Predict

```bash
# Evaluate trained model
python scripts/evaluate.py --experiment-root experiments/denom_resnet50

# Run inference on an image
python scripts/predict.py --experiment-root experiments/denom_resnet50 --image data/test_note.jpg
```

### 5. Launch Streamlit Web Dashboard

```bash
python scripts/dashboard.py
```

---

## Datasets & Resources

1. **Denomination Recognition**:
   * [Bangladeshi Banknote Dataset (Kaggle)](https://www.kaggle.com/datasets/rahnumatasnim1604103/bangladeshi-banknote-dataset/data)
2. **Authenticity Analysis**:
   * [Bangladeshi Counterfeit Currency Image Dataset (Mendeley Data)](https://data.mendeley.com/datasets/gzzz5nrvbn/1)
   * [JaalTaka Dataset (Mendeley Data)](https://data.mendeley.com/datasets/2m7wk5cy4c/2)
3. **Quality & Damage Assessment**:
   * Custom / internal dataset repository under `data/raw/quality/`

---

## Documentation Map

* **[Comprehensive User Guide](USER_GUIDE.md)** — In-depth guide for CLI usage, configuration schemas, API reference, training, and dashboard customization.
* **[System Architecture](docs/architecture.md)** — Architectural design principles, experiment layers, and workflow diagrams.
* **[Post-Phase Development Context](docs/post_phase_8_context.md)** — Detailed technical implementation status across all development phases.

---

## Testing & Verification

Run the test suite using `pytest`:

```bash
pytest
```

---
*Created for the Bangladeshi Banknote Authentication Project.*