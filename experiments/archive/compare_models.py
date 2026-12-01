
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import create_dataset

# Same 63 validation images for both models
val_ds = create_dataset("val", efficientnet=True)

y_true = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

models = {
    "Original EfficientNet": "models/tomato_efficientnet.keras",
    "Improved EfficientNet": "models/tomato_efficientnet_clean.keras"
}

for name, path in models.items():

    model = tf.keras.models.load_model(path)

    predictions = model.predict(val_ds, verbose=0)

    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    print(f"\n{name}")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))
