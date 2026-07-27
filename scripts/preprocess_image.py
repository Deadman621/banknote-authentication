#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from src.core.experiment import load_preprocessing_configs
from src.preprocessing.preprocess import Preprocessor
from src.utils.image import save_image

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess an image.")

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input Image.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Preprocessed Image.",
    )

    return parser.parse_args()

def main() -> None:
    print("Hello")
    args = parse_args()

    src: Path = args.input
    dst: Path = args.output

    if not src.is_file():
        raise FileNotFoundError(f"Input is not a file: {src}")

    if src.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {src.suffix}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    preprocessing_config, logging_config = load_preprocessing_configs()

    preprocessor = Preprocessor(
        preprocessing_config,
        logging_config,
    )

    image = preprocessor.preprocess_image(src)
    print(save_image(image, dst.stem, dst))

if __name__ == "__main__":
    main()