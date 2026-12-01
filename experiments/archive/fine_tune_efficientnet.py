
import tensorflow as tf
from pathlib import Path

from src.config import SEED
from src.data_pipeline import create_dataset

tf.keras.utils.set_random_seed(SEED)

# 1. Load previously trained EfficientNet
model = tf.keras.models.load_model(
    "models/tomato_efficientnet.keras"
)

# 2. Find the pretrained EfficientNet base
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "efficientnet" in layer.name.lower()
)

# 3. Enable fine-tuning
base_model.trainable = True

# Keep most layers frozen
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Fine-tune last 20 layers, except BatchNormalization
for layer in base_model.layers[-20:]:
    layer.trainable = not isinstance(
        layer, tf.keras.layers.BatchNormalization
    )

# 4. Load dataset
train_ds = create_dataset(
    "train",
    training=True,
    efficientnet=True
)

val_ds = create_dataset(
    "val",
    efficientnet=True
)

# 5. Recompile with small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Training callbacks
Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/tomato_efficientnet_finetuned.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# 7. Fine-tune
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks
)

# 8. Evaluate
loss, accuracy = model.evaluate(val_ds)

print("\nFine-Tuned EfficientNet Results")
print("Validation Accuracy:", round(accuracy * 100, 2), "%")
print("Validation Loss:", round(loss, 4))
print("Saved: models/tomato_efficientnet_finetuned.keras")
