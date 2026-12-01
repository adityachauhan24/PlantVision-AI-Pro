
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

from src.plantvillage_pipeline import create_dataset, CLASSES

# Validation only; test set stays untouched
val_ds = create_dataset("val")

model = tf.keras.models.load_model(
    "models/tomato_plantvillage.keras"
)

y_true = np.concatenate([
    labels.numpy() for _, labels in val_ds
])

probabilities = model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

print("\nPLANTVILLAGE VALIDATION EVALUATION")
print("Accuracy:", round(accuracy_score(y_true, y_pred) * 100, 2), "%")
print("Macro F1:", round(f1_score(y_true, y_pred, average="macro"), 4))

print("\nCLASSIFICATION REPORT\n")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    zero_division=0
))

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

plt.title("PlantVillage EfficientNet - Validation")
plt.tight_layout()

Path("reports").mkdir(exist_ok=True)
plt.savefig(
    "reports/plantvillage_validation_confusion_matrix.png",
    dpi=200
)

plt.show()
