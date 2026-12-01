
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.mobilenet_segmentation import create_dataset
MODEL_PATH = "models/plantseg_mobilenetv2_finetuned.keras"
THRESHOLD = 0.35

REPORT_PATH = Path("reports/mobilenetv2_finetuned_test_results.json")

def main():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Untouched held-out test split
    test_ds = create_dataset("test")

    all_dice = []
    all_iou = []
    all_precision = []
    all_recall = []

    for images, masks in test_ds:
        probabilities = model.predict(images, verbose=0)

        y_true = masks.numpy() > 0.5
        y_pred = probabilities >= THRESHOLD

        intersection = np.sum(
            y_true & y_pred,
            axis=(1, 2, 3)
        ).astype(np.float64)

        true_pixels = np.sum(
            y_true,
            axis=(1, 2, 3)
        ).astype(np.float64)

        pred_pixels = np.sum(
            y_pred,
            axis=(1, 2, 3)
        ).astype(np.float64)

        union = true_pixels + pred_pixels - intersection

        eps = 1e-6

        dice = (2 * intersection + eps) / (
            true_pixels + pred_pixels + eps
        )

        iou = (intersection + eps) / (
            union + eps
        )

        precision = (intersection + eps) / (
            pred_pixels + eps
        )

        recall = (intersection + eps) / (
            true_pixels + eps
        )

        all_dice.extend(dice.tolist())
        all_iou.extend(iou.tolist())
        all_precision.extend(precision.tolist())
        all_recall.extend(recall.tolist())

    results = {
        "model": MODEL_PATH,
        "threshold": THRESHOLD,
        "test_images": len(all_dice),
        "mean_dice": float(np.mean(all_dice)),
        "mean_iou": float(np.mean(all_iou)),
        "mean_precision": float(np.mean(all_precision)),
        "mean_recall": float(np.mean(all_recall))
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print("\nFINAL SEGMENTATION TEST RESULTS")
    print("Test images:", results["test_images"])
    print("Threshold:", results["threshold"])
    print("Mean Dice:", round(results["mean_dice"], 4))
    print("Mean IoU:", round(results["mean_iou"], 4))
    print(
        "Mean Precision:",
        round(results["mean_precision"], 4)
    )
    print(
        "Mean Recall:",
        round(results["mean_recall"], 4)
    )
    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
