from __future__ import annotations

from pathlib import Path
from typing import Optional

from dataclasses import dataclass
from numpy.typing import NDArray

from src.application.deployment import (
    DeploymentInference,
    ModuleOutput,
)


@dataclass(slots=True)
class ModulePrediction:
    label: str
    confidence: float
    gradcam: Optional[NDArray]


@dataclass(slots=True)
class DashboardPrediction:
    denomination: ModulePrediction
    authenticity: ModulePrediction
    quality: ModulePrediction


def _to_module_prediction(output: ModuleOutput) -> ModulePrediction:
    """Convert a deployment ModuleOutput to a dashboard ModulePrediction."""
    return ModulePrediction(
        label=output.label,
        confidence=output.confidence,
        gradcam=output.gradcam_overlay,
    )


class DashboardApplication:
    """High-level dashboard application that delegates to the deployment layer.

    The deployment layer handles:
    - Loading the minimal inference config (configs/inference.yaml)
    - Loading all three module models concurrently
    - Preprocessing the image once
    - Running inference on all three modules concurrently
    - Generating Grad-CAM overlays concurrently
    - Aggregating results
    """

    def __init__(self, config_path: str | Path | None = None, run_gradcam: bool = True, max_workers: int = 3) -> None:
        """Initialize the dashboard application.

        Args:
            config_path: Path to inference config. Defaults to configs/inference.yaml.
            run_gradcam: Whether to generate Grad-CAM overlays.
            max_workers: Max threads for concurrent inference.
        """
        if isinstance(config_path, str):
            config_path = Path(config_path)
        self._deployment = DeploymentInference(
            config_path=config_path,
            run_gradcam=run_gradcam,
            max_workers=max_workers,
        )

    def predict(self, image: NDArray) -> DashboardPrediction:
        """Runs denomination, authenticity and quality models
        concurrently on a single image.

        Args:
            image: RGB image as numpy array of shape (H, W, 3), dtype uint8.

        Returns:
            DashboardPrediction containing the results from all modules.
        """
        result = self._deployment.predict(image)

        return DashboardPrediction(
            denomination=_to_module_prediction(result.denomination),
            authenticity=_to_module_prediction(result.authenticity),
            quality=_to_module_prediction(result.quality),
        )