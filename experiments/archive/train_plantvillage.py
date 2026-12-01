
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from src.config import SEED
from src.plantvillage_pipeline import (
    CLASSES, IMAGE_SIZE, get_split, create_dataset
)

tf.keras.utils.set_random_seed(SEED)

MODEL_PATH = Path("models/tomato_plantvillage.keras")
REPORT_DIR = Path("reports")
MODEL_PATH.parent.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load training and validation data
train_ds = create_dataset("train", training=True)
val_ds = create_dataset("val")

# Handle class imbalance
_, labels = get_split("train")
counts = np.bincount(labels, minlength=len(CLASSES))

class_weights = {
    i: len(labels) / (len(CLASSES) * int(counts[i]))
    for i in range(len(CLASSES))
}

print("Training class counts:", counts.tolist())
print("Class weights:", class_weights)

# Training-only augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
])

# Pretrained feature extractor
base_model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(*IMAGE_SIZE, 3)
)

base_model.trainable = False

# Classification model
inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
x = augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(
    len(CLASSES), activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# Train on PlantVillage
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

# Evaluate saved best model
best_model = tf.keras.models.load_model(str(MODEL_PATH))
loss, accuracy = best_model.evaluate(val_ds)

print("\nPLANTVILLAGE VALIDATION RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Loss:", round(loss, 4))

# Save class mapping and training history
with (REPORT_DIR / "plantvillage_classes.json").open("w") as f:
    json.dump(CLASSES, f, indent=2)

with (REPORT_DIR / "plantvillage_history.json").open("w") as f:
    json.dump(
        {key: [float(v) for v in values]
         for key, values in history.history.items()},
        f,
        indent=2
    )

print("Saved model:", MODEL_PATH)
