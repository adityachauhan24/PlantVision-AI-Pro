
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.segmentation_dataset import create_dataset

MODEL_PATH = "models/plantseg_unet.keras"

# Load model without recompiling custom loss/metrics
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Use validation data, not test data
val_ds = create_dataset("val")

images, true_masks = next(iter(val_ds))

# U-Net predicts probability for each pixel
predictions = model.predict(images, verbose=0)

fig, axes = plt.subplots(4, 4, figsize=(14, 13))

for i in range(4):
    image = images[i].numpy()
    true_mask = true_masks[i].numpy().squeeze()

    probability = predictions[i].squeeze()
    predicted_mask = probability > 0.5

    # Highlight predicted diseased pixels in red
    overlay = image.copy()
    overlay[predicted_mask] = (
        0.5 * overlay[predicted_mask]
        + 0.5 * np.array([1.0, 0.0, 0.0])
    )

    panels = [
        image,
        true_mask,
        predicted_mask,
        overlay
    ]

    titles = [
        "Original Image",
        "Actual Mask",
        "Predicted Mask",
        "Disease Overlay"
    ]

    for j in range(4):
        axes[i, j].imshow(
            panels[j],
            cmap="gray" if j in [1, 2] else None,
            vmin=0 if j in [1, 2] else None,
            vmax=1 if j in [1, 2] else None
        )
        axes[i, j].set_title(titles[j])
        axes[i, j].axis("off")

plt.tight_layout()

Path("reports").mkdir(exist_ok=True)

plt.savefig(
    "reports/unet_predictions.png",
    dpi=180
)

plt.show()

print("Saved: reports/unet_predictions.png")
