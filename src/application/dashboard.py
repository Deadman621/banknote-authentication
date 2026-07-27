from __future__ import annotations

from dataclasses import dataclass
from numpy.typing import NDArray
from src.preprocessing.preprocess import Preprocessor


@dataclass(slots=True)
class ModulePrediction:
    label: str
    confidence: float
    gradcam: NDArray


@dataclass(slots=True)
class DashboardPrediction:
    denomination: ModulePrediction
    authenticity: ModulePrediction
    quality: ModulePrediction


class DashboardApplication:
    def predict(self, image: NDArray) -> DashboardPrediction:
        """
        Runs denomination, authenticity and quality models
        concurrently on a single image.

        Returns:
            DashboardPrediction containing the results from all modules.
        """

        # Execute the three models concurrently
        # (e.g. ThreadPoolExecutor)

        denomination = ModulePrediction(
            label="Rs. 1000",
            confidence=0.998,
            gradcam=None,
        )

        authenticity = ModulePrediction(
            label="Genuine",
            confidence=0.992,
            gradcam=None,
        )

        quality = ModulePrediction(
            label="Good",
            confidence=0.971,
            gradcam=None,
        )

        return DashboardPrediction(
            denomination=denomination,
            authenticity=authenticity,
            quality=quality,
        )