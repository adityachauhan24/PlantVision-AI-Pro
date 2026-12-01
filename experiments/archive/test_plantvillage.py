
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from src.plantvillage_pipeline import (
    create_dataset,
    CLASSES
)

MODEL_PATH = "models/tomato_plantvillage.keras"
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# Load selected model
model = tf.keras.models.load_model(MODEL_PATH)

# Load held-out test images
test_ds = create_dataset("test")

# True labels
y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

# Predict disease labels
probabilities = model.predict(test_ds, verbose=1)

y_pred = np.argmax(probabilities, axis=1)

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    zero_division=0
)

print("\nFINAL PLANTVILLAGE TEST RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("\n", report)

# Save metrics
metrics = {
    "model": "EfficientNetB0",
    "dataset": "PlantVillage",
    "test_images": len(y_true),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1)
}

with (REPORT_DIR / "plantvillage_test_results.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(CLASSES)))
)

fig, ax = plt.subplots(figsize=(11, 8))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

plt.title("PlantVillage - Final Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "plantvillage_test_confusion_matrix.png",
    dpi=200
)

plt.show()

print("\nResults saved successfully!")
