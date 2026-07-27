"""
Deployment layer for concurrent inference across denomination, authenticity,
and quality modules.

This is a self-contained module that:
- Loads a minimal inference-specific config (configs/inference.yaml)
- Preprocesses the image once
- Runs inference on all three modules concurrently via multithreading
- Runs Grad-CAM for all three modules concurrently
- Aggregates results
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from src.checkpoint.io import load_checkpoint
from src.explainability.gradcam import GradCAM
from src.explainability.target import resolve_target_layer
from src.explainability.visualization import overlay_heatmap
from src.inference.predictor import Predictor
from src.inference.state import PredictionResult
from src.models.registry import ModelRegistry
from src.preprocessing.preprocess import Preprocessor
from src.utils.device import resolve_device
from src.utils.io import load_yaml
from src.utils.paths import CONFIG_DIR


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ModuleInferenceConfig:
    """Configuration for a single module (denomination, authenticity, quality)."""
    experiment_path: Path
    checkpoint: str
    model: str
    num_classes: int
    class_names: tuple[str, ...]
    gradcam_target_layer: str | None = None


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Top-level inference configuration loaded from configs/inference.yaml."""
    device: torch.device
    preprocessing: dict[str, Any]
    modules: dict[str, ModuleInferenceConfig]


def load_inference_config(path: Path | None = None) -> InferenceConfig:
    """Load the minimal inference config from YAML.

    Args:
        path: Path to inference config file. Defaults to configs/inference.yaml.

    Returns:
        An InferenceConfig instance.
    """
    if path is None:
        path = CONFIG_DIR / "inference.yaml"

    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise TypeError(f"Config file {path} must be a mapping.")

    device_name = raw.get("device", "auto")
    device = resolve_device(str(device_name))

    preprocessing = raw.get("preprocessing", {})

    modules_raw: dict[str, Any] = raw.get("modules", {})
    modules: dict[str, ModuleInferenceConfig] = {}

    for name, cfg in modules_raw.items():
        class_names = tuple(cfg.get("class_names", []))
        modules[name] = ModuleInferenceConfig(
            experiment_path=Path(str(cfg["experiment_path"])),
            checkpoint=str(cfg["checkpoint"]),
            model=str(cfg["model"]),
            num_classes=int(cfg["num_classes"]),
            class_names=class_names,
            gradcam_target_layer=cfg.get("gradcam_target_layer"),
        )

    return InferenceConfig(
        device=device,
        preprocessing=preprocessing,
        modules=modules,
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def build_module_model(module_cfg: ModuleInferenceConfig, device: torch.device) -> nn.Module:
    """Build and load a model for a single module.

    Args:
        module_cfg: Module inference configuration.
        device: Target device.

    Returns:
        A loaded model in eval mode.
    """
    model = ModelRegistry.get_model(
        model_name=module_cfg.model,
        num_classes=module_cfg.num_classes,
        pretrained=False,
    )

    checkpoint_path = (
        module_cfg.experiment_path
        / "checkpoints"
        / module_cfg.checkpoint
    )

    load_checkpoint(path=checkpoint_path, model=model)

    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Grad-CAM helpers
# ---------------------------------------------------------------------------

def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: NDArray[np.uint8],
    target_layer_str: str | None = None,
    target_class: int | None = None,
) -> NDArray[np.uint8]:
    """Generate a Grad-CAM overlay for a single model.

    Args:
        model: The trained model.
        image_tensor: Preprocessed image of shape (C, H, W) on the correct device.
        original_image: Original RGB image of shape (H, W, 3) for overlay.
        target_layer_str: Dotted path to the target layer. If None, auto-resolve.
        target_class: Class index to explain. If None, use predicted class.

    Returns:
        RGB overlay image of shape (H, W, 3).
    """
    if target_layer_str is not None:
        target = resolve_target_layer(model, target_layer_str)
    else:
        target = resolve_target_layer(model)

    gradcam = GradCAM(model=model, target_layer=target)

    result = gradcam.generate(
        image_tensor,  # (C, H, W) — the generate method expects 3D
        target_class=target_class,
    )

    # Upsample heatmap to match the original image size
    orig_h, orig_w = original_image.shape[:2]
    cam_h, cam_w = result.heatmap.shape[:2] # e.g. 224, 224

    # Re-calculate the letterbox bounding box inside the square CAM space
    scale = cam_w / max(orig_w, orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    pad_left = (cam_w - new_w) // 2
    pad_top = (cam_h - new_h) // 2

    # Crop out the black padded areas so only the active note region remains
    valid_cam = result.heatmap[pad_top : pad_top + new_h, pad_left : pad_left + new_w]

    # Resize ONLY the valid note region back to original image dimensions
    heatmap_resized = cv2.resize(
        valid_cam, 
        (orig_w, orig_h), 
        interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)

    return overlay_heatmap(original_image, heatmap_resized)

# for debugging only
def generate_gradcam_padded(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: NDArray[np.uint8],
    image_size: int = 224,
    target_layer_str: str | None = None,
    target_class: int | None = None,
) -> NDArray[np.uint8]:
    """Generate a Grad-CAM overlay rendered directly on the padded canvas.

    Useful for debugging background padding artifacts and edge bias.
    """
    from PIL import Image as PILImage
    # Re-import or use your existing resize_and_pad helper
    from src.augmentation.transforms import resize_and_pad

    if target_layer_str is not None:
        target = resolve_target_layer(model, target_layer_str)
    else:
        target = resolve_target_layer(model)

    gradcam = GradCAM(model=model, target_layer=target)

    result = gradcam.generate(
        image_tensor,  # (C, H, W)
        target_class=target_class,
    )

    # 1. Create the exact padded canvas that the CNN saw
    pil_img = PILImage.fromarray(original_image)
    padded_pil = resize_and_pad(pil_img, image_size)
    padded_canvas = np.array(padded_pil)

    # 2. Resize heatmap to match the padded canvas size (e.g., 224x224)
    heatmap: NDArray[np.float32] = cv2.resize(
        result.heatmap,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)

    # 3. Overlay directly onto the padded image
    return overlay_heatmap(padded_canvas, heatmap)

# ---------------------------------------------------------------------------
# Inference pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ModuleOutput:
    """Output from a single module after inference + Grad-CAM."""
    label: str
    confidence: float
    gradcam_overlay: Optional[NDArray[np.uint8]]


@dataclass(frozen=True, slots=True)
class DeploymentPrediction:
    """Aggregated prediction from all three modules."""
    denomination: ModuleOutput
    authenticity: ModuleOutput
    quality: ModuleOutput


def _run_single_module(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: NDArray[np.uint8],
    class_names: tuple[str, ...],
    gradcam_target_layer: str | None,
    run_gradcam: bool,
) -> ModuleOutput:
    """Run inference + optional Grad-CAM for a single module.

    Args:
        model: Loaded model.
        image_tensor: Preprocessed image tensor (1, C, H, W).
        original_image: Original RGB image for overlay.
        class_names: Class label names.
        gradcam_target_layer: Optional Grad-CAM target layer.
        run_gradcam: Whether to generate Grad-CAM.

    Returns:
        ModuleOutput with label, confidence, and optional gradcam overlay.
    """
    predictor = Predictor(model)
    result: PredictionResult = predictor.predict(image_tensor)

    label = (
        class_names[result.predicted_class]
        if result.predicted_class < len(class_names)
        else str(result.predicted_class)
    )

    gradcam_overlay = None
    if run_gradcam:
        gradcam_overlay = generate_gradcam(
            model=model,
            image_tensor=image_tensor.squeeze(0),  # (C, H, W) for gradcam
            original_image=original_image,
            target_layer_str=gradcam_target_layer,
            target_class=result.predicted_class,
        )

    return ModuleOutput(
        label=label,
        confidence=result.confidence,
        gradcam_overlay=gradcam_overlay,
    )


class DeploymentInference:
    """Orchestrates concurrent inference across all three modules.

    Usage::

        deployment = DeploymentInference()
        result = deployment.predict(image_np)
        # result.denomination.label, result.denomination.gradcam_overlay, etc.
    """

    def __init__(self, config_path: Path | None = None, run_gradcam: bool = True, max_workers: int = 3) -> None:
        """Initialize the deployment inference engine.

        Args:
            config_path: Path to inference config. Defaults to configs/inference.yaml.
            run_gradcam: Whether to generate Grad-CAM overlays.
            max_workers: Max threads for concurrent inference.
        """
        self._config = load_inference_config(config_path)
        self._run_gradcam = run_gradcam
        self._max_workers = max_workers
        self._allow_missing_models = True

        self._logger = logging.getLogger(__name__)

        # Build preprocessor from the preprocessing config dict
        # We re-use the Preprocessor from src.preprocessing.preprocess
        from src.core.config import (
            AlignedOutputConfig,
            CannyConfig,
            ContourConfig,
            LoggingConfig,
            PreprocessingConfig as CorePreprocessingConfig,
        )

        pp = self._config.preprocessing
        canny = pp.get("canny", {})
        contour = pp.get("contour", {})
        aligned = pp.get("aligned_output", {})

        self._preprocessing_config = CorePreprocessingConfig(
            gaussian_kernel=tuple(pp.get("gaussian_kernel", [5, 5])),
            gaussian_sigma=float(pp.get("gaussian_sigma", 0)),
            resize_max_dim=int(pp.get("resize_max_dim", 1500)),
            debug=bool(pp.get("debug", False)),
            debug_output_dir=str(pp.get("debug_output_dir", "data/processed")),
            canny=CannyConfig(
                adaptive=bool(canny.get("adaptive", True)),
                lower=int(canny.get("lower", 50)),
                upper=int(canny.get("upper", 150)),
            ),
            contour=ContourConfig(
                min_area_ratio=float(contour.get("min_area_ratio", 0.05)),
                approx_epsilon=float(contour.get("approx_epsilon", 0.03)),
            ),
            aligned_output=AlignedOutputConfig(
                width=int(aligned.get("width", 224)),
                height=int(aligned.get("height", 224)),
            ),
        )

        self._preprocessor = Preprocessor(
            self._preprocessing_config,
            LoggingConfig(level="INFO"),
        )

        # ---- Load models concurrently ----
        self._models: dict[str, nn.Module] = {}

        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="load") as executor:
            futures = {
                executor.submit(build_module_model, cfg, self._config.device): name
                for name, cfg in self._config.modules.items()
            }

            for future in as_completed(futures):
                name = futures[future]
                try:
                    self._models[name] = future.result()
                    self._logger.info("Loaded model for module '%s' on %s",name, self._config.device)
                except Exception as exc:
                    if self._allow_missing_models:
                        self._logger.warning("Skipping module '%s': %s", name, exc)
                    else:
                        self._logger.error("Failed to load model for module '%s': %s", name, exc)
                        raise

        # ---- Determine eval image size ----
        self._image_size = int(self._config.preprocessing.get("image_size", 224))

        # ---- Build eval transform ----
        from src.augmentation.transforms import build_eval_transforms

        self._eval_transform = build_eval_transforms(self._image_size)
        self._logger.info(
            "DeploymentInference initialized: %d modules, image_size=%d",
            len(self._models), self._image_size,
        )

    @property
    def config(self) -> InferenceConfig:
        """Return the loaded inference configuration."""
        return self._config

    def predict(self, image: NDArray[np.uint8]) -> DeploymentPrediction:
        """Run the full inference pipeline: preprocess → concurrent inference → Grad-CAM.

        Args:
            image: RGB image as numpy array of shape (H, W, 3), dtype uint8.

        Returns:
            DeploymentPrediction containing results from all three modules.
        """
        # ---- Step 1: Preprocess (once) ----
        processed = self._preprocessor.preprocess_image(image)

        # The preprocessor returns BGR np.ndarray — we need RGB for transforms
        # and for visualization.
        if processed.ndim == 3 and processed.shape[2] == 3:
            # Assume BGR from OpenCV pipeline
            import cv2 as _cv2
            processed_rgb = _cv2.cvtColor(processed, _cv2.COLOR_BGR2RGB)
        else:
            # Grayscale fallback — stack to 3-channel
            processed_rgb = np.stack([processed] * 3, axis=-1)

        processed_rgb = cast(NDArray[np.uint8], processed_rgb)

        from PIL import Image as _PILImage

        pil_image = _PILImage.fromarray(processed_rgb)

        # ---- Step 2: Convert to tensor ----
        tensor = self._eval_transform(pil_image).unsqueeze(0)  # (1, C, H, W)
        tensor = tensor.to(self._config.device)

        # ---- Step 3: Run concurrent inference on all modules ----
        outputs: dict[str, ModuleOutput] = {}

        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="infer") as executor:
            futures: dict[Any, str] = {}
            for name, cfg in self._config.modules.items():
                model = self._models.get(name)

                if model is None:
                    outputs[name] = ModuleOutput(
                        label="<ModuleNotFound>",
                        confidence=0.0,
                        gradcam_overlay=None,
                    )
                    continue

                futures[
                    executor.submit(
                        _run_single_module,
                        model=model,
                        image_tensor=tensor,
                        original_image=processed_rgb,
                        class_names=cfg.class_names,
                        gradcam_target_layer=cfg.gradcam_target_layer,
                        run_gradcam=self._run_gradcam,
                    )
                ] = name

            for future in as_completed(futures):
                name = futures[future]
                try:
                    outputs[name] = future.result()
                    self._logger.debug(
                        "Module '%s' inference complete: %s (%.4f)",
                        name,
                        outputs[name].label,
                        outputs[name].confidence,
                    )
                except Exception as exc:
                    self._logger.error("Module '%s' inference failed: %s", name, exc)
                    outputs[name] = ModuleOutput(
                        label="Error",
                        confidence=0.0,
                        gradcam_overlay=None,
                    )

        return DeploymentPrediction(
            denomination=outputs.get("denomination", ModuleOutput("Unknown", 0.0, None)),
            authenticity=outputs.get("authenticity", ModuleOutput("Unknown", 0.0, None)),
            quality=outputs.get("quality", ModuleOutput("Unknown", 0.0, None)),
        )