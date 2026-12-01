
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import layers

from src.config import IMAGE_SIZE, SEED
from src.data_pipeline import create_dataset, load_clean_split
from src.classifier_dataset import CLASSES

# 1. Set random seed
tf.keras.utils.set_random_seed(SEED)

# 2. Load clean dataset
train_ds = create_dataset(
    "train", training=True, efficientnet=True
)

val_ds = create_dataset(
    "val", efficientnet=True
)

# 3. Calculate class weights
paths, labels = load_clean_split("train")

counts = np.bincount(
    labels, minlength=len(CLASSES)
)

total = len(labels)

class_weights = {
    i: total / (len(CLASSES) * counts[i])
    for i in range(len(CLASSES))
}

print("Training images:", total)
print("Class counts:", counts)
print("Class weights:", class_weights)

# 4. Data augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
])

# 5. Load pretrained EfficientNet
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(*IMAGE_SIZE, 3)
)

base_model.trainable = False

# 6. Build model
inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

x = augmentation(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(128, activation="relu")(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    len(CLASSES), activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# 7. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Callbacks
Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "models/tomato_efficientnet_clean.keras",
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3
    )
]

# 9. Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=25,
    class_weight=class_weights,
    callbacks=callbacks
)

# 10. Load best saved model and evaluate
best_model = tf.keras.models.load_model(
    "models/tomato_efficientnet_clean.keras"
)

loss, accuracy = best_model.evaluate(val_ds)

print("\nIMPROVED EFFICIENTNET RESULTS")
print("Validation Accuracy:", round(accuracy * 100, 2), "%")
print("Validation Loss:", round(loss, 4))

print("Model: models/tomato_efficientnet_clean.keras")
