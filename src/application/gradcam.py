from __future__ import annotations

from pathlib import Path

from typing import Union

from src.application.experiment import ExperimentContext
from src.augmentation.transforms import build_eval_transforms
from src.explainability.gradcam import GradCAM
from src.explainability.target import resolve_target_layer
from src.explainability.visualization import overlay_heatmap

from PIL import Image

from torch import nn
from numpy.typing import NDArray

import cv2
import numpy as np

ImageInput = Union[Path, Image.Image]

class GradCAMApplication:
    """
    Application layer for Grad-CAM generation.
    """

    def generate(
        self,
        context: ExperimentContext,
        model: nn.Module,
        image: ImageInput,
        target_layer: str | None = None,
        target_class: int | None = None,
    ):

        model = model.to(context.device)
        model.eval()

        if isinstance(image, Path):
            image = Image.open(image)

        image = image.convert("RGB")

        image_size = context.config.dataset.image_size

        # Keep the original-resolution image for visualisation
        original = np.asarray(image)

        # Resize only for model inference
        transform = build_eval_transforms(image_size)
        tensor = transform(image)

        target = resolve_target_layer(
            model,
            target_layer,
        )

        gradcam = GradCAM(
            model=model,
            target_layer=target,
        )

        result = gradcam.generate(
            tensor,
            target_class=target_class,
        )

        # Upsample CAM to the original image size
        heatmap: NDArray[np.float32] = cv2.resize(
            result.heatmap,
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        overlay = overlay_heatmap(original, heatmap)

        return result, overlay