"""Tests for the deployment inference pipeline (src/application/deployment.py).

These tests verify:
- Config loading from YAML
- Model building and checkpoint loading
- Grad-CAM generation
- Single module inference
- Full concurrent inference pipeline
- Error handling during inference
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn
from torch.optim import SGD

from src.application.deployment import (
    DeploymentInference,
    DeploymentPrediction,
    InferenceConfig,
    ModuleInferenceConfig,
    ModuleOutput,
    _run_single_module,
    build_module_model,
    generate_gradcam,
    load_inference_config,
)
from src.checkpoint.io import save_checkpoint
from src.utils.paths import CONFIG_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ToyConvModel(nn.Module):
    """Minimal CNN with a Conv2d layer for Grad-CAM testing."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(8, num_classes)

        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.bias.copy_(
                torch.tensor([1.0, 2.0, 5.0], dtype=torch.float32)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


def _create_checkpoint(path: Path, num_classes: int = 3) -> nn.Module:
    """Create a toy checkpoint and save it. Returns the model."""
    model = ToyConvModel(num_classes=num_classes)
    optimizer = SGD(model.parameters(), lr=0.1)
    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        epoch=1,
        global_step=10,
    )
    return model


def _dummy_image(h: int = 224, w: int = 224) -> NDArray[np.uint8]:
    """Create a dummy RGB image."""
    return np.random.randint(0, 256, size=(h, w, 3), dtype=np.uint8)


def _dummy_tensor(batch: bool = True) -> torch.Tensor:
    """Create a dummy image tensor."""
    t = torch.randn(3, 224, 224)
    if batch:
        t = t.unsqueeze(0)
    return t


# ---------------------------------------------------------------------------
# Tests: load_inference_config
# ---------------------------------------------------------------------------


def test_load_inference_config_default_path():
    """load_inference_config should load from configs/inference.yaml by default."""
    config = load_inference_config()
    assert isinstance(config, InferenceConfig)
    assert isinstance(config.device, torch.device)
    assert isinstance(config.preprocessing, dict)
    assert "denomination" in config.modules
    assert "authenticity" in config.modules
    assert "quality" in config.modules


def test_load_inference_config_custom_path(tmp_path: Path):
    """load_inference_config should load from a custom YAML path."""
    yaml_path = tmp_path / "custom_inference.yaml"
    yaml_content = """
device: cpu
preprocessing:
  image_size: 224
  resize_max_dim: 1500
  gaussian_kernel: [5, 5]
  gaussian_sigma: 0
  debug: false
  debug_output_dir: data/processed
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
    experiment_path: /tmp/experiments/denom
    checkpoint: best.pt
    model: cnn
    num_classes: 9
    class_names: ["2", "5", "10", "20", "50", "100", "500", "1000"]
    gradcam_target_layer: features.6
"""
    yaml_path.write_text(yaml_content)

    config = load_inference_config(yaml_path)
    assert config.device == torch.device("cpu")
    assert config.preprocessing["image_size"] == 224
    assert "denomination" in config.modules
    denom = config.modules["denomination"]
    assert denom.num_classes == 9
    assert denom.model == "cnn"
    assert denom.gradcam_target_layer == "features.6"


def test_load_inference_config_missing_modules(tmp_path: Path):
    """load_inference_config should handle empty modules."""
    yaml_path = tmp_path / "empty_modules.yaml"
    yaml_path.write_text("device: cpu\npreprocessing: {}\nmodules: {}\n")
    config = load_inference_config(yaml_path)
    assert config.modules == {}


def test_load_inference_config_invalid_type(tmp_path: Path):
    """load_inference_config should raise TypeError for non-dict YAML."""
    yaml_path = tmp_path / "invalid.yaml"
    yaml_path.write_text("[1, 2, 3]\n")
    with pytest.raises(TypeError, match="must be a mapping"):
        load_inference_config(yaml_path)


# ---------------------------------------------------------------------------
# Tests: build_module_model
# ---------------------------------------------------------------------------


def test_build_module_model(tmp_path: Path):
    """build_module_model should load a model from checkpoint."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint_path = checkpoint_dir / "best.pt"
    _create_checkpoint(checkpoint_path, num_classes=3)

    module_cfg = ModuleInferenceConfig(
        experiment_path=tmp_path,
        checkpoint="best.pt",
        model="cnn",
        num_classes=3,
        class_names=("A", "B", "C"),
        gradcam_target_layer="features.0",
    )

    model = build_module_model(module_cfg, torch.device("cpu"))
    assert isinstance(model, nn.Module)
    assert not model.training  # eval mode


def test_build_module_model_missing_checkpoint(tmp_path: Path):
    """build_module_model should raise FileNotFoundError for missing checkpoint."""
    module_cfg = ModuleInferenceConfig(
        experiment_path=tmp_path,
        checkpoint="nonexistent.pt",
        model="cnn",
        num_classes=3,
        class_names=("A", "B", "C"),
    )

    with pytest.raises(FileNotFoundError):
        build_module_model(module_cfg, torch.device("cpu"))


# ---------------------------------------------------------------------------
# Tests: generate_gradcam
# ---------------------------------------------------------------------------


def test_generate_gradcam_returns_overlay():
    """generate_gradcam should return an RGB overlay image."""
    model = ToyConvModel(num_classes=3)
    model.eval()

    image_tensor = _dummy_tensor(batch=False)
    original_image = _dummy_image()

    overlay = generate_gradcam(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
        target_layer_str="features.0",
    )

    assert isinstance(overlay, np.ndarray)
    assert overlay.dtype == np.uint8
    assert overlay.shape == (224, 224, 3)


def test_generate_gradcam_auto_resolve_target():
    """generate_gradcam should auto-resolve target layer when not specified."""
    model = ToyConvModel(num_classes=3)
    model.eval()

    image_tensor = _dummy_tensor(batch=False)
    original_image = _dummy_image()

    overlay = generate_gradcam(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
        target_layer_str=None,
    )

    assert isinstance(overlay, np.ndarray)
    assert overlay.shape == (224, 224, 3)


# ---------------------------------------------------------------------------
# Tests: _run_single_module
# ---------------------------------------------------------------------------


def test_run_single_module_without_gradcam():
    """_run_single_module should return ModuleOutput with label and confidence."""
    model = ToyConvModel(num_classes=3)
    model.eval()

    image_tensor = _dummy_tensor(batch=True)
    original_image = _dummy_image()
    class_names = ("Class A", "Class B", "Class C")

    output = _run_single_module(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
        class_names=class_names,
        gradcam_target_layer=None,
        run_gradcam=False,
    )

    assert isinstance(output, ModuleOutput)
    assert output.label in class_names
    assert 0.0 <= output.confidence <= 1.0
    assert output.gradcam_overlay is None


def test_run_single_module_with_gradcam():
    """_run_single_module should include Grad-CAM overlay when requested."""
    model = ToyConvModel(num_classes=3)
    model.eval()

    image_tensor = _dummy_tensor(batch=True)
    original_image = _dummy_image()
    class_names = ("Class A", "Class B", "Class C")

    output = _run_single_module(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
        class_names=class_names,
        gradcam_target_layer="features.0",
        run_gradcam=True,
    )

    assert isinstance(output, ModuleOutput)
    assert output.label in class_names
    assert 0.0 <= output.confidence <= 1.0
    assert output.gradcam_overlay is not None
    assert output.gradcam_overlay.shape == (224, 224, 3)


def test_run_single_module_fallback_label():
    """_run_single_module should fall back to numeric label if class_names is too short."""
    model = ToyConvModel(num_classes=3)
    model.eval()

    image_tensor = _dummy_tensor(batch=True)
    original_image = _dummy_image()
    # Only 1 class name for a 3-class model
    class_names = ("Only",)

    output = _run_single_module(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
        class_names=class_names,
        gradcam_target_layer=None,
        run_gradcam=False,
    )

    # The predicted class (2) is >= len(class_names), so it should be a numeric string
    assert output.label == "2"


# ---------------------------------------------------------------------------
# Tests: DeploymentInference (integration with mocked models)
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_inference_yaml(tmp_path: Path) -> Path:
    """Create a minimal inference YAML pointing to tmp_path checkpoints."""
    # Create checkpoint directories and files for all three modules
    for module in ("denomination", "authenticity", "quality"):
        ckpt_dir = tmp_path / module / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        _create_checkpoint(ckpt_dir / "best.pt", num_classes=3)

    yaml_path = tmp_path / "test_inference.yaml"
    yaml_content = f"""
device: cpu
preprocessing:
  image_size: 224
  resize_max_dim: 1500
  gaussian_kernel: [5, 5]
  gaussian_sigma: 0
  debug: false
  debug_output_dir: {tmp_path}/processed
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
    experiment_path: {tmp_path}/denomination
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Two", "Five", "Ten"]
    gradcam_target_layer: features.0
  authenticity:
    experiment_path: {tmp_path}/authenticity
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Genuine", "Counterfeit", "Suspicious"]
    gradcam_target_layer: features.0
  quality:
    experiment_path: {tmp_path}/quality
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Good", "Damaged", "Worn"]
    gradcam_target_layer: features.0
"""
    yaml_path.write_text(yaml_content)
    return yaml_path


def test_deployment_inference_initialization(mock_inference_yaml: Path):
    """DeploymentInference should initialize and load all models."""
    deployment = DeploymentInference(
        config_path=mock_inference_yaml,
        run_gradcam=False,
        max_workers=3,
    )

    assert len(deployment._models) == 3
    assert "denomination" in deployment._models
    assert "authenticity" in deployment._models
    assert "quality" in deployment._models

    for name, model in deployment._models.items():
        assert isinstance(model, nn.Module)
        assert not model.training


def test_deployment_inference_predict(mock_inference_yaml: Path):
    """DeploymentInference.predict should return a DeploymentPrediction with all modules."""
    deployment = DeploymentInference(
        config_path=mock_inference_yaml,
        run_gradcam=False,
        max_workers=3,
    )

    image = _dummy_image()
    result = deployment.predict(image)

    assert isinstance(result, DeploymentPrediction)
    assert isinstance(result.denomination, ModuleOutput)
    assert isinstance(result.authenticity, ModuleOutput)
    assert isinstance(result.quality, ModuleOutput)

    # All modules should have valid predictions
    for module_name in ("denomination", "authenticity", "quality"):
        output = getattr(result, module_name)
        assert output.label != "Error", f"{module_name} returned error"
        assert output.label != "Unknown", f"{module_name} returned unknown"
        assert 0.0 <= output.confidence <= 1.0
        assert output.gradcam_overlay is None  # run_gradcam=False


def test_deployment_inference_predict_with_gradcam(mock_inference_yaml: Path):
    """DeploymentInference.predict should include Grad-CAM when enabled."""
    deployment = DeploymentInference(
        config_path=mock_inference_yaml,
        run_gradcam=True,
        max_workers=3,
    )

    image = _dummy_image()
    result = deployment.predict(image)

    for module_name in ("denomination", "authenticity", "quality"):
        output = getattr(result, module_name)
        assert output.gradcam_overlay is not None
        assert output.gradcam_overlay.shape == (224, 224, 3)
        assert output.gradcam_overlay.dtype == np.uint8


def test_deployment_inference_config_property(mock_inference_yaml: Path):
    """DeploymentInference.config should return the loaded InferenceConfig."""
    deployment = DeploymentInference(
        config_path=mock_inference_yaml,
        run_gradcam=False,
    )

    config = deployment.config
    assert isinstance(config, InferenceConfig)
    assert "denomination" in config.modules
    assert config.modules["denomination"].num_classes == 3


def test_deployment_inference_error_handling(tmp_path: Path):
    """DeploymentInference should handle a module that fails during inference."""
    # Create a valid config but with a broken model for one module
    ckpt_dir = tmp_path / "denomination" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    _create_checkpoint(ckpt_dir / "best.pt", num_classes=3)

    yaml_path = tmp_path / "partial_fail.yaml"
    yaml_content = f"""
device: cpu
preprocessing:
  image_size: 224
  resize_max_dim: 1500
  gaussian_kernel: [5, 5]
  gaussian_sigma: 0
  debug: false
  debug_output_dir: {tmp_path}/processed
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
    experiment_path: {tmp_path}/denomination
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Two", "Five", "Ten"]
    gradcam_target_layer: features.0
  authenticity:
    experiment_path: {tmp_path}/nonexistent
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Genuine", "Counterfeit", "Suspicious"]
    gradcam_target_layer: features.0
  quality:
    experiment_path: {tmp_path}/nonexistent
    checkpoint: best.pt
    model: cnn
    num_classes: 3
    class_names: ["Good", "Damaged", "Worn"]
    gradcam_target_layer: features.0
"""
    yaml_path.write_text(yaml_content)

    # Should raise because authenticity and quality checkpoints don't exist
    with pytest.raises(FileNotFoundError):
        DeploymentInference(
            config_path=yaml_path,
            run_gradcam=False,
            max_workers=3,
        )