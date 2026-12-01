
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

from src.config import IMAGE_SIZE, EPOCHS, LEARNING_RATE, SEED
from src.data_pipeline import create_dataset
from src.classifier_dataset import CLASSES

# Reproducibility
tf.keras.utils.set_random_seed(SEED)

# Load datasets
train_ds = create_dataset("train", training=True)
val_ds = create_dataset("val")

# Data augmentation (training only)
augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# Build CNN
model = models.Sequential([
    layers.Input(shape=(*IMAGE_SIZE, 3)),

    augmentation,

    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(len(CLASSES), activation="softmax")
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Create model directory
Path("models").mkdir(exist_ok=True)

# Training callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/tomato_cnn.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Evaluate on validation data
val_loss, val_accuracy = model.evaluate(val_ds)

print("\nValidation Accuracy:", round(val_accuracy * 100, 2), "%")
print("Validation Loss:", round(val_loss, 4))
print("Model saved at: models/tomato_cnn.keras")
