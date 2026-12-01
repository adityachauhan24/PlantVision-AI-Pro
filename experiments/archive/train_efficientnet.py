
import tensorflow as tf
from tensorflow.keras import layers, Model
from pathlib import Path

from src.config import IMAGE_SIZE, EPOCHS, SEED
from src.data_pipeline import create_dataset
from src.classifier_dataset import CLASSES

# Reproducibility
tf.keras.utils.set_random_seed(SEED)

# 1. Load datasets
# EfficientNet expects RGB pixel values in 0-255 range
train_ds = create_dataset(
    "train",
    training=True,
    efficientnet=True
)

val_ds = create_dataset(
    "val",
    efficientnet=True
)

# 2. Data augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# 3. Load pretrained EfficientNetB0
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# 4. Freeze pretrained layers
base_model.trainable = False

# 5. Build classification model
inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

x = augmentation(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(CLASSES),
    activation="softmax"
)(x)

model = Model(inputs, outputs)

# 6. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 7. Save directory
Path("models").mkdir(exist_ok=True)

# 8. Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/tomato_efficientnet.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# 9. Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 10. Evaluate validation performance
val_loss, val_accuracy = model.evaluate(val_ds)

print("\nEfficientNet Validation Results")
print("Accuracy:", round(val_accuracy * 100, 2), "%")
print("Loss:", round(val_loss, 4))

print("\nSaved model: models/tomato_efficientnet.keras")
