from pathlib import Path
from typing import Union

import numpy as np
from numpy.typing import NDArray

ImageInput = Union[Path, NDArray[np.uint8]]

from .scanner.note_detector import NoteDetector
from src.core.config import LoggingConfig, PreprocessingConfig
from src.utils.image import load_image


class Preprocessor:
    def __init__(self, config: PreprocessingConfig, logging: LoggingConfig) -> None:
        self.note_detector = NoteDetector(config, logging)

    def preprocess_image(self, image: Path | NDArray[np.uint8]) -> NDArray[np.uint8]:
        if isinstance(image, Path):
            original = load_image(image)
        else:
            original = image

        processed = self.note_detector.process(original)

        if processed is None:
            return original

        return np.asarray(processed).astype(np.uint8)