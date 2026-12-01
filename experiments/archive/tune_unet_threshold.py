
import numpy as np
import tensorflow as tf

from src.mobilenet_segmentation import create_dataset


MODEL_PATH = "models/plantseg_deeplab.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

val_ds = create_dataset("val")

thresholds = [
    0.2, 0.25, 0.3, 0.35, 0.4,
    0.45, 0.5, 0.55, 0.6, 0.7
]

scores = {
    t: {"dice": [], "iou": []}
    for t in thresholds
}

for images, masks in val_ds:
    predictions = model.predict(images, verbose=0)

    y_true = masks.numpy() > 0.5

    for threshold in thresholds:
        y_pred = predictions >= threshold

        intersection = np.sum(
            y_true & y_pred, axis=(1, 2, 3)
        )

        true_pixels = np.sum(
            y_true, axis=(1, 2, 3)
        )

        pred_pixels = np.sum(
            y_pred, axis=(1, 2, 3)
        )

        dice = (
            2 * intersection + 1e-6
        ) / (
            true_pixels + pred_pixels + 1e-6
        )

        union = true_pixels + pred_pixels - intersection

        iou = (
            intersection + 1e-6
        ) / (
            union + 1e-6
        )

        scores[threshold]["dice"].extend(dice)
        scores[threshold]["iou"].extend(iou)


print("\nU-NET THRESHOLD COMPARISON\n")

best_threshold = None
best_dice = -1

for threshold in thresholds:
    dice = np.mean(scores[threshold]["dice"])
    iou = np.mean(scores[threshold]["iou"])

    print(
        f"Threshold: {threshold} | "
        f"Dice: {dice:.4f} | "
        f"IoU: {iou:.4f}"
    )

    if dice > best_dice:
        best_dice = dice
        best_threshold = threshold

print("\nBEST THRESHOLD:", best_threshold)
print("BEST VALIDATION DICE:", round(best_dice, 4))
