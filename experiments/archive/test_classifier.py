
import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.data_pipeline import create_dataset
from src.classifier_dataset import CLASSES

# Load selected classifier
model = tf.keras.models.load_model(
    "models/tomato_efficientnet.keras"
)

# Load untouched test dataset
test_ds = create_dataset(
    "test",
    efficientnet=True
)

# True labels
y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

# Predictions
probabilities = model.predict(test_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

# Final results
print("\nFINAL TEST RESULTS")

print(
    "Test Accuracy:",
    round(accuracy_score(y_true, y_pred) * 100, 2),
    "%"
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred))
