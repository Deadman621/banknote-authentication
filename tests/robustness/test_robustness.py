import json
from pathlib import Path
import numpy as np
from PIL import Image

from src.application.dashboard import DashboardApplication
from src.utils.image import load_image


def process_images(images_dir: str = "./tests/robustness/images", output_dir: str = "./tests/robustness/gradcam") -> None:
    input_path = Path(images_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Supported image extensions
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    image_files = sorted(
        [p for p in input_path.iterdir() if p.suffix.lower() in valid_extensions]
    )

    if not image_files:
        print(f"No valid images found in {images_dir}")
        return

    app = DashboardApplication()
    results = {}

    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        image = load_image(str(img_path))
        predictions = app.predict(image)

        # 1. Save Numerical Results
        results[img_path.name] = {
            "denomination": {
                "label": predictions.denomination.label,
                "confidence": float(predictions.denomination.confidence),
            },
            "authenticity": {
                "label": predictions.authenticity.label,
                "confidence": float(predictions.authenticity.confidence),
            },
            "quality": {
                "label": predictions.quality.label,
                "confidence": float(predictions.quality.confidence),
            },
        }

        # 2. Save only the denomination Grad-CAM image directly via PIL
        if predictions.denomination.gradcam is not None:
            save_path = output_path / img_path.name
            gradcam_arr = predictions.denomination.gradcam.astype(np.uint8)
            Image.fromarray(gradcam_arr).save(save_path)

    # 3. Save aggregate numerical results
    json_path = output_path / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nProcessing complete!")
    print(f"- Saved {len(image_files)} Grad-CAM visualizations to: {output_path}")
    print(f"- Saved numerical predictions to: {json_path}")


if __name__ == "__main__":
    process_images()