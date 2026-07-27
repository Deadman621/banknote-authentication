import matplotlib.pyplot as plt

from src.application.dashboard import DashboardApplication
from src.utils.image import load_image

if __name__ == "__main__":
    app = DashboardApplication()

    image_path = "/workspace/image.png"
    image = load_image(image_path)

    predictions = app.predict(image)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    modules = [
        ("Denomination", predictions.denomination),
        ("Authenticity", predictions.authenticity),
        ("Quality", predictions.quality),
    ]

    positions = [(0, 1), (1, 0), (1, 1)]

    for (title, prediction), (r, c) in zip(modules, positions):
        ax = axes[r, c]

        if prediction.gradcam is not None:
            ax.imshow(prediction.gradcam)
        else:
            ax.text(
                0.5,
                0.5,
                "Module Not Found",
                ha="center",
                va="center",
                fontsize=14,
            )

        ax.set_title(
            f"{title}\n"
            f"Label: {prediction.label}\n"
            f"Confidence: {prediction.confidence:.2%}"
        )
        ax.axis("off")

    plt.tight_layout()

    output = "/workspace/gradcam_results.png"
    plt.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved visualization to {output}")