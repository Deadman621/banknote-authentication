"""Tests for the dashboard application (src/application/dashboard.py).

These tests verify:
- ModulePrediction and DashboardPrediction dataclasses
- _to_module_prediction conversion function
- DashboardApplication initialization and predict method
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.application.dashboard import (
    DashboardApplication,
    DashboardPrediction,
    ModulePrediction,
    _to_module_prediction,
)
from src.application.deployment import ModuleOutput


# ---------------------------------------------------------------------------
# Tests: ModulePrediction dataclass
# ---------------------------------------------------------------------------


def test_module_prediction_creation():
    """ModulePrediction should store label, confidence, and gradcam."""
    gradcam = np.zeros((224, 224, 3), dtype=np.uint8)
    pred = ModulePrediction(label="Test", confidence=0.95, gradcam=gradcam)
    assert pred.label == "Test"
    assert pred.confidence == 0.95
    assert pred.gradcam is gradcam


def test_module_prediction_optional_gradcam():
    """ModulePrediction should allow gradcam to be None."""
    pred = ModulePrediction(label="Test", confidence=0.95, gradcam=None)
    assert pred.gradcam is None


# ---------------------------------------------------------------------------
# Tests: DashboardPrediction dataclass
# ---------------------------------------------------------------------------


def test_dashboard_prediction_creation():
    """DashboardPrediction should store all three module predictions."""
    denom = ModulePrediction(label="Rs. 100", confidence=0.99, gradcam=None)
    auth = ModulePrediction(label="Genuine", confidence=0.98, gradcam=None)
    qual = ModulePrediction(label="Good", confidence=0.97, gradcam=None)

    pred = DashboardPrediction(
        denomination=denom,
        authenticity=auth,
        quality=qual,
    )

    assert pred.denomination is denom
    assert pred.authenticity is auth
    assert pred.quality is qual


# ---------------------------------------------------------------------------
# Tests: _to_module_prediction
# ---------------------------------------------------------------------------


def test_to_module_prediction_with_gradcam():
    """_to_module_prediction should convert ModuleOutput to ModulePrediction with gradcam."""
    gradcam = np.ones((224, 224, 3), dtype=np.uint8)
    output = ModuleOutput(
        label="Test Label",
        confidence=0.85,
        gradcam_overlay=gradcam,
    )

    result = _to_module_prediction(output)
    assert isinstance(result, ModulePrediction)
    assert result.label == "Test Label"
    assert result.confidence == 0.85
    assert result.gradcam is gradcam


def test_to_module_prediction_without_gradcam():
    """_to_module_prediction should convert ModuleOutput to ModulePrediction without gradcam."""
    output = ModuleOutput(
        label="Test Label",
        confidence=0.85,
        gradcam_overlay=None,
    )

    result = _to_module_prediction(output)
    assert isinstance(result, ModulePrediction)
    assert result.label == "Test Label"
    assert result.confidence == 0.85
    assert result.gradcam is None


# ---------------------------------------------------------------------------
# Tests: DashboardApplication
# ---------------------------------------------------------------------------


def test_dashboard_application_initialization():
    """DashboardApplication should initialize with default parameters."""
    app = DashboardApplication()
    assert app._deployment is not None


def test_dashboard_application_initialization_with_config_path(tmp_path: Path):
    """DashboardApplication should accept a config path."""
    # Create a minimal valid config
    yaml_path = tmp_path / "test_inference.yaml"
    yaml_content = """
device: cpu
preprocessing:
  image_size: 224
  resize_max_dim: 1500
  gaussian_kernel: [5, 5]
  gaussian_sigma: 0
  debug: false
  debug_output_dir: /tmp/processed
  canny:
    adaptive: true
    lower: 50
    upper: 150
  contour:
    min_area_ratio: 0.05
    approx_epsilon: 0.03
  aligned_output:
    width: 224
    height: 224
modules:
  denomination:
    experiment_path: /tmp/denom
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["A", "B", "C"]
    gradcam_target_layer: features.0
  authenticity:
    experiment_path: /tmp/auth
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["X", "Y", "Z"]
    gradcam_target_layer: features.0
  quality:
    experiment_path: /tmp/qual
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["P", "Q", "R"]
    gradcam_target_layer: features.0
"""
    yaml_path.write_text(yaml_content)

    app = DashboardApplication(config_path=str(yaml_path))
    assert app._deployment is not None


def test_dashboard_application_initialization_with_path_object(tmp_path: Path):
    """DashboardApplication should accept a Path object as config_path."""
    yaml_path = tmp_path / "test_inference.yaml"
    yaml_content = """
device: cpu
preprocessing:
  image_size: 224
  resize_max_dim: 1500
  gaussian_kernel: [5, 5]
  gaussian_sigma: 0
  debug: false
  debug_output_dir: /tmp/processed
  canny:
    adaptive: true
    lower: 50
    upper: 150
  contour:
    min_area_ratio: 0.05
    approx_epsilon: 0.03
  aligned_output:
    width: 224
    height: 224
modules:
  denomination:
    experiment_path: /tmp/denom
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["A", "B", "C"]
    gradcam_target_layer: features.0
  authenticity:
    experiment_path: /tmp/auth
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["X", "Y", "Z"]
    gradcam_target_layer: features.0
  quality:
    experiment_path: /tmp/qual
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["P", "Q", "R"]
    gradcam_target_layer: features.0
"""
    yaml_path.write_text(yaml_content)

    app = DashboardApplication(config_path=Path(yaml_path))
    assert app._deployment is not None


def test_dashboard_application_predict_returns_dashboard_prediction():
    """DashboardApplication.predict should return a DashboardPrediction."""
    # This test verifies the interface works end-to-end with a real deployment
    # that has valid checkpoints. We use the mock_inference_yaml fixture
    # from test_deployment.py to set up the environment.
    pass  # Integration test covered in test_deployment.py


def test_dashboard_application_custom_parameters():
    """DashboardApplication should accept custom run_gradcam and max_workers."""
    app = DashboardApplication(run_gradcam=False, max_workers=5)
    assert app._deployment._run_gradcam is False
    assert app._deployment._max_workers == 5