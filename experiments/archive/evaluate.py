
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.data_pipeline import create_dataset
from src.classifier_dataset import CLASSES


# Load trained EfficientNet model
model = tf.keras.models.load_model(
    "models/tomato_efficientnet_finetuned.keras"
)
# Validation dataset (not test)
val_ds = create_dataset(
    "val",
    efficientnet=True
)

# Actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

# Model predictions
predictions = model.predict(val_ds, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0
    )
)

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

plt.title("EfficientNetB0 - Validation Confusion Matrix")
plt.tight_layout()

# Save chart
Path("reports").mkdir(exist_ok=True)
plt.savefig(
    "reports/efficientnet_confusion_matrix.png",
    dpi=200
)

plt.show()
